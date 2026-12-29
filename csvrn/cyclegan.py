# -*- coding: utf-8 -*-
"""Improved CycleGAN (Section 4.1).


Components
----------
FPNGenerator        : initial conv -> 2 down-samples -> FPN fusion ->
                      9 ResBlocks -> 2 up-samples -> tanh
PatchGAN            : 5 conv blocks, 70x70 receptive field
SobelEdgeLoss       : L1 between Sobel edge maps
LSGAN adversarial + cycle + identity losses

Usage sketch
------------
    G_AB = FPNGenerator(); G_BA = FPNGenerator()
    D_A  = PatchGAN();     D_B  = PatchGAN()
    ...
    loss = lsgan_g(D_B(G_AB(a))) + 10*cycle + 5*identity + 1*edge
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Reflection-padded 3x3 conv block with a skip connection."""

    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3),
            nn.InstanceNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3),
            nn.InstanceNorm2d(dim),
        )

    def forward(self, x):
        return x + self.block(x)


class FPNGenerator(nn.Module):
    """CycleGAN generator with a feature-pyramid fusion module."""

    def __init__(self, in_ch=3, base=64, n_blocks=9, fpn_ch=128, use_fpn=True):
        super().__init__()
        self.use_fpn = use_fpn
        # 1. initial convolution
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, base, 7),
            nn.InstanceNorm2d(base),
            nn.ReLU(inplace=True),
        )
        # 2. down-sampling encoder
        self.down1 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, 2, 1),
            nn.InstanceNorm2d(base * 2),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, 3, 2, 1),
            nn.InstanceNorm2d(base * 4),
            nn.ReLU(inplace=True),
        )
        # 3. feature pyramid enhancement: lateral 1x1 + top-down add
        self.lateral_hi = nn.Conv2d(base * 2, fpn_ch, 1)   # FPN layer 1
        self.lateral_lo = nn.Conv2d(base * 4, fpn_ch, 1)   # FPN layer 0
        self.fpn_out = nn.Sequential(
            nn.Conv2d(fpn_ch if use_fpn else base * 4, base * 4, 1, 1, 0),
            nn.InstanceNorm2d(base * 4),
            nn.ReLU(inplace=True),
        )
        # 4. transformation
        self.blocks = nn.Sequential(*[ResidualBlock(base * 4)
                                      for _ in range(n_blocks)])
        # 5. up-sampling decoder
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(base * 4, base * 2, 3, 2, 1, 1),
            nn.InstanceNorm2d(base * 2),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(base * 2, base, 3, 2, 1, 1),
            nn.InstanceNorm2d(base),
            nn.ReLU(inplace=True),
        )
        # 6. final layer
        self.tail = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(base, in_ch, 7),
            nn.Tanh(),
        )

    def forward(self, x):
        f0 = self.stem(x)          # 256
        f1 = self.down1(f0)        # 128
        f2 = self.down2(f1)        # 64
        if self.use_fpn:
            # pyramid aggregation at the bottleneck: fine detail (f1) is
            # pooled to the coarse resolution and added to the semantic
            # features (f2)
            p_lo = self.lateral_lo(f2)                              # 64
            p_hi = F.avg_pool2d(self.lateral_hi(f1), kernel_size=2)  # 64
            x = self.fpn_out(p_lo + p_hi)                           # 256 @ 64
        else:
            x = self.fpn_out(f2)
        x = self.blocks(x)
        x = self.up1(x)                                             # 128
        x = self.up2(x)                                             # 256
        return self.tail(x)


class PatchGAN(nn.Module):
    """70x70 patch discriminator (3.3.2)."""

    def __init__(self, in_ch=3, n_layers=3, base=64):
        super().__init__()
        layers = [nn.Conv2d(in_ch, base, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2 ** n, 8)
            layers += [
                nn.Conv2d(base * prev, base * mult, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(base * mult),
                nn.LeakyReLU(0.2, True),
            ]
        layers += [nn.Conv2d(base * mult, 1, 4, 1, 1)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
_SOBEL_Y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])


class SobelEdgeLoss(nn.Module):
    """L1 distance between Sobel edge maps of prediction and target (3.3.3)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("kx", _SOBEL_X.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("ky", _SOBEL_Y.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def edge(self, x):
        gx = F.conv2d(x, self.kx, padding=1, groups=3)
        gy = F.conv2d(x, self.ky, padding=1, groups=3)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred, target):
        return F.l1_loss(self.edge(pred), self.edge(target))


def lsgan_d(real_logits, fake_logits):
    """Least-squares discriminator loss (3.3.3)."""
    return 0.5 * (F.mse_loss(real_logits, torch.ones_like(real_logits)) +
                  F.mse_loss(fake_logits, torch.zeros_like(fake_logits)))


def lsgan_g(fake_logits):
    return F.mse_loss(fake_logits, torch.ones_like(fake_logits))


class CycleGANLoss(nn.Module):
    """Total objective of 3.3.3.

    L = L_GAN + lambda_cyc * L_cyc + lambda_id * L_id + lambda_edge * L_edge
    """

    def __init__(self, lambda_cyc=10.0, lambda_id=5.0, lambda_edge=1.0):
        super().__init__()
        self.lambda_cyc = lambda_cyc
        self.lambda_id = lambda_id
        self.lambda_edge = lambda_edge
        self.edge = SobelEdgeLoss()

    def generator_loss(self, d_b_fake, rec_a, real_a, id_a, fake_b=None):
        loss = lsgan_g(d_b_fake)
        loss = loss + self.lambda_cyc * F.l1_loss(rec_a, real_a)
        loss = loss + self.lambda_id * F.l1_loss(id_a, real_a)
        if fake_b is not None:
            loss = loss + self.lambda_edge * self.edge(fake_b, real_a)
        return loss


def self_test():
    """Shape / finiteness checks on tiny tensors (CPU)."""
    torch.manual_seed(0)
    G, D = FPNGenerator(), PatchGAN()
    x = torch.randn(1, 3, 256, 256)
    y = G(x)
    assert y.shape == x.shape, y.shape
    logits = D(y)
    print(f"[cyclegan] G: {tuple(x.shape)} -> {tuple(y.shape)}  "
          f"D: {tuple(logits.shape)} (patch logits)")

    crit = CycleGANLoss()
    rec_a, id_a = G(y), G(x)
    loss = crit.generator_loss(D(y), rec_a, x, id_a, fake_b=y)
    assert torch.isfinite(loss)
    print(f"[cyclegan] generator loss = {loss.item():.4f} (finite)")

    edge = SobelEdgeLoss()
    e_same = edge(x, x)
    e_diff = edge(x, torch.randn_like(x))
    assert e_same < 1e-6 < e_diff
    print(f"[cyclegan] Sobel edge loss: identical={e_same.item():.2e}, "
          f"different={e_diff.item():.3f}")

    n_g = sum(p.numel() for p in G.parameters())
    n_d = sum(p.numel() for p in D.parameters())
    print(f"[cyclegan] params: G={n_g / 1e6:.2f}M, D={n_d / 1e6:.2f}M")


if __name__ == "__main__":
    self_test()
