import os
import torch
import hydra
from omegaconf import DictConfig, open_dict
import torchio as tio

from ddpm import Unet3D, GaussianDiffusion
from ddpm.unet import UNet
from ddpm.diffusion import video_tensor_to_gif
from dataset.default import PREPROCESSING_TRANSORMS


def load_and_preprocess_nifti(nifti_path: str, device: torch.device):
    img = tio.ScalarImage(nifti_path)
    img = PREPROCESSING_TRANSORMS(img)
    # return as [B, C, F, H, W]
    tensor = img.data.permute(0, -1, 1, 2).unsqueeze(0).to(device)
    return tensor


def list_common_files(root_dir: str, target_subdir: str, condition_subdir: str):
    tgt_dir = os.path.join(root_dir, target_subdir)
    cond_dir = os.path.join(root_dir, condition_subdir)
    def nii_set(d):
        if not os.path.isdir(d):
            return set()
        return {f for f in os.listdir(d) if f.lower().endswith((".nii", ".nii.gz"))}
    common = sorted(nii_set(tgt_dir) & nii_set(cond_dir))
    return [(os.path.join(tgt_dir, f), os.path.join(cond_dir, f), f) for f in common]


@hydra.main(config_path='../config', config_name='base_cfg', version_base=None)
def main(cfg: DictConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(cfg.model.gpus)

    # ensure results folder composed with dataset name and postfix
    with open_dict(cfg):
        cfg.model.results_folder = os.path.join(
            cfg.model.results_folder, cfg.dataset.name, cfg.model.results_folder_postfix)

    # build denoising network
    if cfg.model.denoising_fn == 'Unet3D':
        net = Unet3D(
            dim=cfg.model.diffusion_img_size,
            dim_mults=cfg.model.dim_mults,
            channels=cfg.model.diffusion_num_channels,
        ).to(device)
    elif cfg.model.denoising_fn == 'UNet':
        net = UNet(
            in_ch=cfg.model.diffusion_num_channels,
            out_ch=cfg.model.diffusion_num_channels,
            spatial_dims=3,
        ).to(device)
    else:
        raise ValueError(f"Unknown denoising_fn: {cfg.model.denoising_fn}")

    diffusion = GaussianDiffusion(
        net,
        vqgan_ckpt=cfg.model.vqgan_ckpt,
        image_size=cfg.model.diffusion_img_size,
        num_frames=cfg.model.diffusion_depth_size,
        channels=cfg.model.diffusion_num_channels,
        timesteps=cfg.model.timesteps,
        loss_type=cfg.model.loss_type,
    ).to(device)

    # optionally load a checkpoint (ema + model)
    load_path = getattr(cfg.model, 'load_milestone', None)
    if load_path:
        # checkpoints saved during training contain online 'model' and EMA 'ema'
        # state dicts of the whole GaussianDiffusion; UNet weights live under 'denoise_fn.'
        ckpt = torch.load(load_path, map_location=device)
        state = ckpt.get('ema', ckpt.get('model', None))
        if state is None:
            raise RuntimeError(f"Checkpoint missing 'model'/'ema' keys: {load_path}")
        # Strip 'denoise_fn.' prefix if present; also handle optional 'module.' prefix
        def strip_prefix(sd, prefix):
            return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        load_dict = None
        # try 'denoise_fn.'
        if any(k.startswith('denoise_fn.') for k in state.keys()):
            load_dict = strip_prefix(state, 'denoise_fn.')
        # try 'module.denoise_fn.' (DDP)
        elif any(k.startswith('module.denoise_fn.') for k in state.keys()):
            load_dict = strip_prefix(state, 'module.denoise_fn.')
        else:
            # fall back to raw dict (may already be the UNet sd)
            load_dict = state
        msg = net.load_state_dict(load_dict, strict=False)
        try:
            # torch >=1.12 returns _IncompatibleKeys
            missing, unexpected = msg.missing_keys, msg.unexpected_keys
        except Exception:
            missing, unexpected = [], []
        if missing or unexpected:
            print(f"[warn] non-strict load: missing={missing}, unexpected={unexpected}")
        net.eval()

    # prepare condition / target (single-file or dataset mode)
    cond_path = getattr(cfg.model, 'fixed_condition_path', None)
    target_path = getattr(cfg.model, 'fixed_target_path', None)

    # fixed sampling seed if provided
    fixed_seed = getattr(cfg.model, 'fixed_sampling_seed', None)

    os.makedirs(cfg.model.results_folder, exist_ok=True)

    # helper to save gifs
    from einops import rearrange
    def save_gif(tensor, path):
        t = torch.nn.functional.pad(tensor.detach().cpu(), (2, 2, 2, 2))
        grid = rearrange(t, 'b c f h w -> c f (b h) w')
        video_tensor_to_gif(grid, path)

    # metrics helpers
    def to_01(x):
        return ((x.detach().float()) + 1.0).div(2.0).clamp(0., 1.)

    def compute_metrics(a, b, max_chunk=64):
        try:
            from torchmetrics.functional.image.ssim import structural_similarity_index_measure
            from torchmetrics.functional.image.psnr import peak_signal_noise_ratio
        except Exception:
            return None, None
        if a is None or b is None:
            return None, None
        a = to_01(a).to(device)
        b = to_01(b).to(device)
        a_slices = a.reshape(-1, a.shape[1], a.shape[3], a.shape[4])
        b_slices = b.reshape(-1, b.shape[1], b.shape[3], b.shape[4])
        n = a_slices.shape[0]
        ssim_vals, psnr_vals = [], []
        with torch.no_grad():
            for start in range(0, n, max_chunk):
                end = min(start + max_chunk, n)
                ssim_vals.append(structural_similarity_index_measure(b_slices[start:end], a_slices[start:end], data_range=1.0))
                psnr_vals.append(peak_signal_noise_ratio(b_slices[start:end], a_slices[start:end], data_range=1.0))
        ssim = torch.stack(ssim_vals).mean().item()
        psnr = torch.stack(psnr_vals).mean().item()
        return ssim, psnr

    import csv
    from datetime import datetime
    csv_path = os.path.join(cfg.model.results_folder, 'sampling_metrics.csv')
    write_header = not os.path.exists(csv_path)
    fields = ['filename', 'timestamp', 'ssim_target_sample', 'psnr_target_sample', 'ssim_target_condition', 'psnr_target_condition']
    with open(csv_path, 'a', newline='') as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=fields)
        if write_header:
            w.writeheader()

        # dataset mode
        if cond_path is None and getattr(cfg.dataset, 'use_paired', False):
            root_dir = cfg.dataset.root_dir
            tgt_sub = getattr(cfg.dataset, 'target_subdir', 'target')
            cond_sub = getattr(cfg.dataset, 'condition_subdir', 'corrupted')
            pairs = list_common_files(root_dir, tgt_sub, cond_sub)
            print(f"Found {len(pairs)} paired files")
            for idx, (tgt_p, cond_p, name) in enumerate(pairs):
                # seed per-file (optional): seed + idx for variation while deterministic
                if fixed_seed is not None:
                    try:
                        sv = int(fixed_seed) + idx
                        torch.manual_seed(sv)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(sv)
                    except Exception:
                        pass
                tgt = load_and_preprocess_nifti(tgt_p, device=device)
                condr = load_and_preprocess_nifti(cond_p, device=device)
                cond_lat = diffusion.encode_condition(condr)
                samp = diffusion.sample(cond=cond_lat, batch_size=1)
                # save gifs
                base = os.path.splitext(os.path.basename(name))[0]
                save_gif(samp, os.path.join(cfg.model.results_folder, f'{base}_sample.gif'))
                save_gif(tgt, os.path.join(cfg.model.results_folder, f'{base}_target.gif'))
                save_gif(condr, os.path.join(cfg.model.results_folder, f'{base}_condition.gif'))
                # metrics
                ssim_ts, psnr_ts = compute_metrics(tgt, samp)
                ssim_tc, psnr_tc = compute_metrics(tgt, condr)
                w.writerow({
                    'filename': name,
                    'timestamp': datetime.now().isoformat(),
                    'ssim_target_sample': ssim_ts,
                    'psnr_target_sample': psnr_ts,
                    'ssim_target_condition': ssim_tc,
                    'psnr_target_condition': psnr_tc,
                })
        else:
            # single-file mode
            if cond_path is None:
                raise RuntimeError('Provide +model.fixed_condition_path or enable dataset.use_paired for dataset sampling')
            cond_img = load_and_preprocess_nifti(cond_path, device=device)
            target_tensor = load_and_preprocess_nifti(target_path, device=device) if target_path else None
            cond = diffusion.encode_condition(cond_img)
            if fixed_seed is not None:
                try:
                    sv = int(fixed_seed)
                    torch.manual_seed(sv)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(sv)
                except Exception:
                    pass
            samples = diffusion.sample(cond=cond, batch_size=cond.shape[0] if isinstance(cond, torch.Tensor) else 1)
            save_gif(samples, os.path.join(cfg.model.results_folder, 'sample.gif'))
            if target_tensor is not None:
                save_gif(target_tensor, os.path.join(cfg.model.results_folder, 'target.gif'))
            save_gif(cond_img, os.path.join(cfg.model.results_folder, 'condition.gif'))
            ssim_ts, psnr_ts = compute_metrics(target_tensor, samples)
            ssim_tc, psnr_tc = compute_metrics(target_tensor, cond_img)
            w.writerow({
                'filename': os.path.basename(cond_path),
                'timestamp': datetime.now().isoformat(),
                'ssim_target_sample': ssim_ts,
                'psnr_target_sample': psnr_ts,
                'ssim_target_condition': ssim_tc,
                'psnr_target_condition': psnr_tc,
            })


if __name__ == '__main__':
    main()
