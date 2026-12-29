# -*- coding: utf-8 -*-
"""ConvNeXt-T.

The module/parameter names mirror the official mmcls ConvNeXt checkpoint
(``convnext-tiny_3rdparty_32xb128_in1k``) so that ImageNet weights can be
loaded by a plain prefix strip:

    backbone.downsample_layers.{0..3}.{0,1}
    backbone.stages.{0..3}.{i}.{depthwise_conv,norm,pointwise_conv1,
                                  pointwise_conv2,gamma}
    backbone.norm3.{weight,bias}
    head.fc.{weight,bias}

CBAM sits *before the residual add* inside every ConvNeXt Block, exactly as

"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cbam import CBAM


class LayerNorm(nn.Module):
    """LayerNorm over channels for NCHW tensors (mmcls-compatible keys)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


def drop_path(x, drop_prob=0.0, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep)
    return x * mask / keep


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, drop_path_rate=0.0, layer_scale_init=1e-6,
                 use_cbam=False, cbam_reduction=16):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.norm = LayerNorm(dim)
        # 1x1 convolution implemented as Linear over channels, exactly like
        # the upstream mmcls ConvNeXt (checkpoint weights are 2-D)
        self.pointwise_conv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pointwise_conv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop_path_rate = drop_path_rate
        self.cbam = CBAM(dim, cbam_reduction) if use_cbam else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.depthwise_conv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)                          # NCHW -> NHWC
        x = self.pointwise_conv1(x)
        x = self.act(x)
        x = self.pointwise_conv2(x)
        x = x.permute(0, 3, 1, 2)                          # NHWC -> NCHW
        x = self.cbam(x)                # CBAM before the residual add (Sec. 4.2)
        x = shortcut + drop_path(x, self.drop_path_rate, self.training) \
            * self.gamma.view(1, -1, 1, 1)
        return x


class ConvNeXtT(nn.Module):
    arch_settings = dict(depths=(3, 3, 9, 3), dims=(96, 192, 384, 768))

    def __init__(self, num_classes=42, use_cbam=False, drop_path_rate=0.0,
                 cbam_reduction=16):
        super().__init__()
        depths, dims = self.arch_settings["depths"], self.arch_settings["dims"]
        self.use_cbam = use_cbam

        # stem + three downsample stages
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(
            nn.Conv2d(3, dims[0], 4, 4),
            LayerNorm(dims[0]),
        ))
        for i in range(1, 4):
            self.downsample_layers.append(nn.Sequential(
                LayerNorm(dims[i - 1]),
                nn.Conv2d(dims[i - 1], dims[i], 2, 2),
            ))

        # blocks: total depth 18, linearly increasing stochastic depth
        total = sum(depths)
        dp_rates = [drop_path_rate * i / max(total - 1, 1) for i in range(total)]
        self.stages = nn.ModuleList()
        k = 0
        for i in range(4):
            blocks = []
            for _ in range(depths[i]):
                blocks.append(ConvNeXtBlock(
                    dims[i], dp_rates[k], use_cbam=use_cbam,
                    cbam_reduction=cbam_reduction))
                k += 1
            self.stages.append(nn.Sequential(*blocks))

        self.norm3 = LayerNorm(dims[-1])
        self.head = nn.Module()
        self.head.fc = nn.Linear(dims[-1], num_classes)
        self.out_dim = dims[-1]
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # ---------------------------------------------------------------- fwd --
    def forward_features(self, x):
        x = self.downsample_layers[0](x)
        for i in range(4):
            x = self.stages[i](x)
            if i < 3:
                x = self.downsample_layers[i + 1](x)
        x = self.norm3(x)
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, x, return_features=False):
        feat = self.forward_features(x)
        if return_features:
            return feat
        return self.head.fc(feat)


def load_imagenet_weights(model, ckpt_path, verbose=True):
    """Load an mmcls ConvNeXt ImageNet checkpoint into ``model``."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)

    own = model.state_dict()
    new, skipped = {}, []
    for k, v in sd.items():
        if k.startswith("head."):
            continue
        key = k[len("backbone."):] if k.startswith("backbone.") else k
        if key in own and own[key].shape == v.shape:
            new[key] = v
        else:
            skipped.append(k)

    missing, unexpected = [], []
    res = model.load_state_dict(new, strict=False)
    missing = [m for m in res.missing_keys]
    unexpected = [u for u in res.unexpected_keys]
    if verbose:
        print(f"[ckpt] loaded {len(new)} tensors from {ckpt_path}")
        print(f"[ckpt] skipped ckpt keys: {len(skipped)} "
              f"(head + unmatched), model missing: {len(missing)} "
              f"(expected: new head + CBAM), unexpected: {len(unexpected)}")
        if missing:
            print(f"[ckpt] missing example: {missing[:3]}")
    return dict(loaded=len(new), missing=missing, unexpected=unexpected)
