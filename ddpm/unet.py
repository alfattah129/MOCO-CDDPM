from ddpm.time_embedding import TimeEmbbeding

import monai.networks.nets as nets
import torch
import torch.nn as nn
from einops import rearrange

from monai.networks.blocks import UnetBasicBlock, UnetResBlock, UnetUpBlock, Convolution, UnetOutBlock
from monai.networks.layers.utils import get_act_layer

class DownBlock(nn.Module):
    def __init__(
            self,
            spatial_dims,
            in_ch,
            out_ch,
            time_emb_dim,
            cond_emb_dim,
            act_name=("swish", {}),
            **kwargs):
        super(DownBlock, self).__init__()
        self.loca_time_embedder = nn.Sequential(
            get_act_layer(name=act_name),
            nn.Linear(time_emb_dim, in_ch)  # in_ch * 2
        )
        # Global condition embedding removed; keep interface but ignore if None
        self.down_op = UnetBasicBlock(
            spatial_dims, in_ch, out_ch, act_name=act_name, **kwargs)

    def forward(self, x, time_emb, cond_emb):
        b, c, *_ = x.shape
        sp_dim = x.ndim-2

        # ------------ Time ----------
        time_emb = self.loca_time_embedder(time_emb)
        time_emb = time_emb.reshape(b, c, *((1,)*sp_dim))
        # scale, shift = time_emb.chunk(2, dim = 1)

        # ------------ Combine ------------
        # x = x * (scale + 1) + shift
        x = x + time_emb

        # ----------- Condition ------------
        # No global condition embedding path

        # ----------- Image ---------
        y = self.down_op(x)
        return y


class UpBlock(nn.Module):
    def __init__(
            self,
            spatial_dims,
            skip_ch,
            enc_ch,
            time_emb_dim,
            cond_emb_dim,
            act_name=("swish", {}),
            **kwargs):
        super(UpBlock, self).__init__()
        self.up_op = UnetUpBlock(spatial_dims, enc_ch,
                                 skip_ch, act_name=act_name, **kwargs)
        self.loca_time_embedder = nn.Sequential(
            get_act_layer(name=act_name),
            nn.Linear(time_emb_dim, skip_ch * 2),
        )
        # Global condition embedding removed; keep interface but ignore if None

    def forward(self, x_skip, x_enc, time_emb, cond_emb):
        b, c, *_ = x_enc.shape
        sp_dim = x_enc.ndim-2

        # ----------- Time --------------
        time_emb = self.loca_time_embedder(time_emb)
        time_emb = time_emb.reshape(b, c, *((1,)*sp_dim))
        # scale, shift = time_emb.chunk(2, dim = 1)

        # -------- Combine -------------
        # y = x * (scale + 1) + shift
        x_enc = x_enc + time_emb

        # ----------- Condition ------------
        # No global condition embedding path

        # ----------- Image -------------
        y = self.up_op(x_enc, x_skip)

        # -------- Combine -------------
        # y = y * (scale + 1) + shift

        return y


class UNet(nn.Module):

    def __init__(self,
                 in_ch=1,
                 out_ch=1,
                 spatial_dims=3,
                 hid_chs=[32,       64,      128,      256,  512],
                 kernel_sizes=[(1, 3, 3), (1, 3, 3), (1, 3, 3),    3,   3],
                 strides=[1,     (1, 2, 2), (1, 2, 2),    1,   1],      #strides=[1,     (1, 2, 2), (1, 2, 2),    2,   2]is modified for 160x160x64 
                 upsample_kernel_sizes=None,
                 act_name=("SWISH", {}),
                 norm_name=("INSTANCE", {"affine": True}),
                 time_embedder=TimeEmbbeding,
                 time_embedder_kwargs={},
                 # True = all but last layer, 0/False=disable, 1=only first layer, ...
                 deep_ver_supervision=True,
                 estimate_variance=False,
                 use_self_conditioning=False,
                 **kwargs
                 ):
        super().__init__()
        if upsample_kernel_sizes is None:
            upsample_kernel_sizes = strides[1:]

        # ------------- Time-Embedder-----------
        self.time_embedder = time_embedder(**time_embedder_kwargs)

        # ------------- Condition-Embedder-----------
        # Global vector conditioning removed; rely on spatial FiLM only
        cond_emb_dim = None

        # ----------- In-Convolution ------------
        in_ch = in_ch*2 if use_self_conditioning else in_ch
        self.inc = UnetBasicBlock(spatial_dims, in_ch, hid_chs[0], kernel_size=kernel_sizes[0], stride=strides[0],
                                  act_name=act_name, norm_name=norm_name, **kwargs)
        
        # ----------- Gated residual fusion (spatial) from condition -----------
        # Map condition latent to first-level hidden width, then fuse with a 1x1 conv
        # and a bounded (sigmoid) per-channel gate. Starts with moderate guidance.
        self.cond_to_hid1 = nn.Conv3d(in_ch, hid_chs[0], kernel_size=3, padding=1)
        self.fuse_conv1 = nn.Sequential(
            nn.Conv3d(hid_chs[0] * 2, hid_chs[0], kernel_size=1),
            get_act_layer(name=act_name),
        )
        # Normalize and bound fused features to stabilize early training
        self.fuse_norm1 = nn.InstanceNorm3d(hid_chs[0], affine=False)
        # Fixed gate strength for stable conditioning (no learning oscillation)
        self.gate1_strength = 0.1

        # ----------- Encoder ----------------
        self.encoders = nn.ModuleList([
            DownBlock(spatial_dims, hid_chs[i-1], hid_chs[i],  time_emb_dim=self.time_embedder.emb_dim,
                      cond_emb_dim=cond_emb_dim,  kernel_size=kernel_sizes[
                          i], stride=strides[i], act_name=act_name,
                      norm_name=norm_name, **kwargs)
            for i in range(1, len(strides))
        ])

        # ------------ Decoder ----------
        self.decoders = nn.ModuleList([
            UpBlock(spatial_dims, hid_chs[i], hid_chs[i+1], time_emb_dim=self.time_embedder.emb_dim,
                    cond_emb_dim=cond_emb_dim, kernel_size=kernel_sizes[i +
                                                                        1], stride=strides[i+1], act_name=act_name,
                    norm_name=norm_name, upsample_kernel_size=upsample_kernel_sizes[i], **kwargs)
            for i in range(len(strides)-1)
        ])

        # --------------- Out-Convolution ----------------
        out_ch_hor = out_ch*2 if estimate_variance else out_ch
        self.outc = UnetOutBlock(
            spatial_dims, hid_chs[0], out_ch_hor, dropout=None)
        if isinstance(deep_ver_supervision, bool):
            deep_ver_supervision = len(
                strides)-2 if deep_ver_supervision else 0
        self.outc_ver = nn.ModuleList([
            UnetOutBlock(spatial_dims, hid_chs[i], out_ch, dropout=None)
            for i in range(1, deep_ver_supervision+1)
        ])

    def forward(self, x_t, t, cond=None, self_cond=None, **kwargs):
        condition = cond
        # x_t [B, C, (D), H, W]
        # t [B,]

        # -------- In-Convolution --------------
        x = [None for _ in range(len(self.encoders)+1)]
        x_t = torch.cat([x_t, self_cond],
                        dim=1) if self_cond is not None else x_t
        x[0] = self.inc(x_t)
        # Gated residual fusion at first encoder level
        if (condition is not None) and (hasattr(condition, 'ndim')) and (condition.ndim == x_t.ndim):
            cond_feat = self.cond_to_hid1(condition)
            fused = self.fuse_conv1(torch.cat([x[0], cond_feat], dim=1))
            # zero-center and bound in [-0.5, 0.5]
            fused = torch.tanh(self.fuse_norm1(fused)) * 0.5
            gate = self.gate1_strength
            x[0] = x[0] + gate * fused

        # -------- Time Embedding (Gloabl) -----------
        time_emb = self.time_embedder(t)  # [B, C]

        # -------- Condition Embedding (Gloabl) -----------
        # Global condition embedding disabled
        cond_emb = None

        # --------- Encoder --------------
        for i in range(len(self.encoders)):
            x[i+1] = self.encoders[i](x[i], time_emb, cond_emb)

        # -------- Decoder -----------
        for i in range(len(self.decoders), 0, -1):
            x[i-1] = self.decoders[i-1](x[i-1], x[i], time_emb, cond_emb)

        # ---------Out-Convolution ------------
        y_hor = self.outc(x[0])
        y_ver = [outc_ver_i(x[i+1])
                 for i, outc_ver_i in enumerate(self.outc_ver)]

        return y_hor  # , y_ver

    def forward_with_cond_scale(self, *args, cond_scale=0., **kwargs):
        return self.forward(*args, **kwargs)


if __name__ == '__main__':
    model = UNet(in_ch=3)
    input = torch.randn((1, 3, 16, 128, 128))
    time = torch.randn((1,))
    out_hor, out_ver = model(input, time)
    print(out_hor[0].shape)
