# -*- coding: utf-8 -*-
"""End-to-end CSVRN training pipeline.

Four steps, in this order:

    1. style transfer     improved CycleGAN, sketch <-> view  (Section 4.1)
    2. translation        G(sketch) and F(view) augmentation
    3. view encoder       CBAM-ConvNeXt-T                      (Section 4.2)
    4. sketch encoder     CBAM-ConvNeXt-T                      (Section 4.2)

Step 2 is inference, not training, but steps 3/4 consume its output.

All functions are importable, so a notebook or a single script can drive
the whole pipeline.
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid, save_image

from . import cyclegan as cg
from .data import (build_augmented, build_samples, subset_modality,
                   summarize)
from .engine import fit
from .paths import CFG, OUTPUT_ROOT, load_classes

# --------------------------------------------------------------------- GAN --
IMAGENET_MEAN = (0.5, 0.5, 0.5)
IMAGENET_STD = (0.5, 0.5, 0.5)


class _ImageSet(torch.utils.data.Dataset):
    def __init__(self, paths, size=256):
        self.paths = paths
        self.tf = transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.Resize(size, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def _cycle(loader):
    while True:
        for batch in loader:
            yield batch


def train_cyclegan(tag="fpn_sobel", arch="fpn", edge="sobel", edge_weight=1.0, identity_weight=5.0,
                   epochs=200, batch=1, lr=2e-5, size=256, base=64, n_blocks=9,
                   sample_every=5, device=None, verbose=True, init_ckpt=None,
                   decay_start_ratio=0.5):
    """Train the improved (or baseline) CycleGAN and return its output dir.

    ``init_ckpt`` resumes from a checkpoint written by an earlier run (same
    architecture / batch); training continues from its ``epoch`` + 1.
    """
    torch.manual_seed(0)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(OUTPUT_ROOT, f"cyclegan_{tag}")
    os.makedirs(out_dir, exist_ok=True)

    tr = build_samples("train")
    a_paths = [s.path for s in tr if s.modality == "sketch"]
    b_paths = [s.path for s in tr if s.modality == "view"]
    if not a_paths or not b_paths:
        raise RuntimeError("need both sketches and views in the train split")
    print(f"[gan] A(sketch)={len(a_paths)} B(view)={len(b_paths)} "
          f"arch={arch} edge={edge} size={size} base={base} "
          f"blocks={n_blocks} bs={batch} epochs={epochs}", flush=True)

    dl_a = DataLoader(_ImageSet(a_paths, size), batch_size=batch, shuffle=True,
                      num_workers=0, drop_last=True)
    dl_b = DataLoader(_ImageSet(b_paths, size), batch_size=batch, shuffle=True,
                      num_workers=0, drop_last=True)

    G_AB = cg.FPNGenerator(n_blocks=n_blocks, base=base, fpn_ch=base * 2,
                           use_fpn=(arch == "fpn")).to(device)
    G_BA = cg.FPNGenerator(n_blocks=n_blocks, base=base, fpn_ch=base * 2,
                           use_fpn=(arch == "fpn")).to(device)
    D_A = cg.PatchGAN().to(device)
    D_B = cg.PatchGAN().to(device)

    opt_G = torch.optim.Adam(list(G_AB.parameters()) + list(G_BA.parameters()),
                             lr=lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(list(D_A.parameters()) + list(D_B.parameters()),
                             lr=lr, betas=(0.5, 0.999))
    edge_loss = cg.SobelEdgeLoss().to(device)

    iters_per_epoch = len(dl_b)
    total_iters = iters_per_epoch * epochs
    decay_start = int(total_iters * decay_start_ratio)

    start_epoch = 1
    if init_ckpt and os.path.exists(init_ckpt):
        ck = torch.load(init_ckpt, map_location="cpu")
        G_AB.load_state_dict(ck["G_AB"])
        G_BA.load_state_dict(ck["G_BA"])
        D_A.load_state_dict(ck["D_A"])
        D_B.load_state_dict(ck["D_B"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        print(f"[gan] resume from {init_ckpt} at epoch {start_epoch}",
              flush=True)

    def lr_at(it):
        if it < decay_start:
            return lr
        return lr * max(0.0, 1.0 - (it - decay_start) /
                        max(total_iters - decay_start, 1))

    log_path = os.path.join(out_dir, "gan_log.csv")
    with open(log_path, "a" if start_epoch > 1 else "w", encoding="utf-8") as f:
        if start_epoch == 1:
            f.write("iter,epoch,lr,D_loss,G_loss,G_gan,G_cyc,G_id,G_edge\n")

    def save_samples(epoch, real_a, real_b):
        with torch.no_grad():
            fb, fa = G_AB(real_a), G_BA(real_b)
        grid = make_grid(torch.cat([real_a[:4], fb[:4], real_b[:4], fa[:4]]),
                         nrow=4, normalize=True, value_range=(-1, 1))
        save_image(grid, os.path.join(out_dir, f"samples_ep{epoch:03d}.png"))

    it = (start_epoch - 1) * iters_per_epoch
    t0 = time.time()
    cyc_a, cyc_b = _cycle(dl_a), _cycle(dl_b)
    last_a = last_b = None

    for epoch in range(start_epoch, epochs + 1):
        for _ in range(iters_per_epoch):
            real_a = next(cyc_a).to(device)
            real_b = next(cyc_b).to(device)
            last_a, last_b = real_a, real_b

            for g in opt_G.param_groups:
                g["lr"] = lr_at(it)
            for g in opt_D.param_groups:
                g["lr"] = lr_at(it)

            fake_b = G_AB(real_a)
            rec_a = G_BA(fake_b)
            fake_a = G_BA(real_b)
            rec_b = G_AB(fake_a)

            g_gan = cg.lsgan_g(D_B(fake_b)) + cg.lsgan_g(D_A(fake_a))
            g_cyc = F.l1_loss(rec_a, real_a) + F.l1_loss(rec_b, real_b)
            g_edge = (edge_loss(fake_b, real_a) + edge_loss(fake_a, real_b)
                      if edge == "sobel" else torch.zeros((), device=device))
            id_a, id_b = G_BA(real_a), G_AB(real_b)
            g_id = F.l1_loss(id_a, real_a) + F.l1_loss(id_b, real_b)

            g_loss = (g_gan + 10.0 * g_cyc + edge_weight * g_edge
                      + identity_weight * g_id)
            opt_G.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_G.step()

            d_loss = cg.lsgan_d(D_A(real_b), D_A(fake_a.detach())) + \
                cg.lsgan_d(D_B(real_a), D_B(fake_b.detach()))
            opt_D.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_D.step()

            it += 1
            if verbose and it % 200 == 0:
                print(f"[gan] ep{epoch} it{it}/{total_iters} "
                      f"D={d_loss.item():.3f} G={g_loss.item():.3f} "
                      f"cyc={g_cyc.item():.3f} id={g_id.item():.3f} "
                      f"edge={g_edge.item():.3f} "
                      f"{(time.time() - t0) / it:.3f}s/it", flush=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"{it},{epoch},{lr_at(it):.6f},"
                            f"{d_loss.item():.4f},{g_loss.item():.4f},"
                            f"{g_gan.item():.4f},{g_cyc.item():.4f},"
                            f"{g_id.item():.4f},{g_edge.item():.4f}\n")

        if epoch % sample_every == 0 or epoch == epochs:
            if last_a is not None:
                save_samples(epoch, last_a, last_b)
            torch.save({"G_AB": G_AB.state_dict(), "G_BA": G_BA.state_dict(),
                        "D_A": D_A.state_dict(), "D_B": D_B.state_dict(),
                        "args": dict(tag=tag, arch=arch, edge=edge,
                                     edge_weight=edge_weight, epochs=epochs,
                                     batch=batch, lr=lr, size=size, base=base,
                                     n_blocks=n_blocks, sample_every=sample_every),
                        "epoch": epoch},
                       os.path.join(out_dir, "latest.pth"))
            print(f"[gan] checkpoint ep{epoch} -> {out_dir}", flush=True)

    torch.save({"G_AB": G_AB.state_dict(), "G_BA": G_BA.state_dict(),
                "D_A": D_A.state_dict(), "D_B": D_B.state_dict(),
                "args": dict(tag=tag, arch=arch, edge=edge,
                             edge_weight=edge_weight, epochs=epochs,
                             batch=batch, lr=lr, size=size, base=base,
                             n_blocks=n_blocks, sample_every=sample_every),
                "epoch": epochs},
               os.path.join(out_dir, "final.pth"))
    print(f"[gan] done in {(time.time() - t0) / 60:.1f} min -> {out_dir}",
          flush=True)
    return out_dir


# -------------------------------------------------------------- translate --
_TF = transforms.Compose([transforms.ToTensor(),
                          transforms.Normalize((0.5,), (0.5,))])


def _load_image(path, size):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return _TF(img)


def _to_uint8(x, size=256):
    x = x.clamp(-1, 1) * 0.5 + 0.5
    x = F.interpolate(x.unsqueeze(0), size=(size, size), mode="bicubic",
                      align_corners=False)[0]
    return (x * 255).round().clamp(0, 255).byte()


def _gaussian_window(ws=11, sigma=1.5, ch=3, device="cpu"):
    x = torch.arange(ws, dtype=torch.float32) - ws // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    win = g.t() @ g
    return win.expand(ch, 1, ws, ws).contiguous().to(device)


def _ssim(x, y, win):
    ch = x.shape[1]
    mu_x = F.conv2d(x, win, padding=5, groups=ch)
    mu_y = F.conv2d(y, win, padding=5, groups=ch)
    sx = F.conv2d(x * x, win, padding=5, groups=ch) - mu_x ** 2
    sy = F.conv2d(y * y, win, padding=5, groups=ch) - mu_y ** 2
    sxy = F.conv2d(x * y, win, padding=5, groups=ch) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) /
            ((mu_x ** 2 + mu_y ** 2 + c1) * (sx + sy + c2))).mean().item()


def _psnr(x, y):
    return 10 * np.log10(1.0 / max(F.mse_loss(x, y).item(), 1e-10))


def _batches(samples, size, bs=8):
    for i in range(0, len(samples), bs):
        chunk = samples[i:i + bs]
        yield chunk, torch.stack([_load_image(s.path, size) for s in chunk])


@torch.no_grad()
def translate_and_score(ckpt, metrics_only=False, device=None, verbose=True):
    """Translate both domains with ``ckpt`` and report SSIM/PSNR.

    Returns ``{"sketch->view->sketch": {...}, "view->sketch->view": {...}}``.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location="cpu")
    ga = ck["args"]
    size = ga["size"]
    G_AB = cg.FPNGenerator(n_blocks=ga["n_blocks"], base=ga["base"],
                           fpn_ch=ga["base"] * 2,
                           use_fpn=(ga["arch"] == "fpn")).to(device).eval()
    G_BA = cg.FPNGenerator(n_blocks=ga["n_blocks"], base=ga["base"],
                           fpn_ch=ga["base"] * 2,
                           use_fpn=(ga["arch"] == "fpn")).to(device).eval()
    G_AB.load_state_dict(ck["G_AB"])
    G_BA.load_state_dict(ck["G_BA"])
    print(f"[translate] {os.path.basename(os.path.dirname(ckpt))} "
          f"epoch={ck['epoch']} size={size}", flush=True)

    all_s = build_samples("train") + build_samples("test")
    sketches = [s for s in all_s if s.modality == "sketch"]
    views = [s for s in all_s if s.modality == "view"]

    root = os.path.join(OUTPUT_ROOT, "translated")
    if not metrics_only:
        classes = {s.cls_name for s in all_s}
        for split in ("train", "test"):
            for mod in ("sketch", "view"):
                for c in classes:
                    os.makedirs(os.path.join(root, mod, split, c),
                                exist_ok=True)

        def save(t, s, modality):
            arr = _to_uint8(t).permute(1, 2, 0).cpu().numpy()
            Image.fromarray(arr).save(
                os.path.join(root, modality, s.split, s.cls_name,
                             os.path.basename(s.path)))

        for chunk, x in _batches(views, size):
            y = G_BA(x.to(device))
            for t, s in zip(y, chunk):
                save(t, s, "sketch")
        print(f"[translate] views -> sketches: {len(views)}", flush=True)

        for chunk, x in _batches(sketches, size):
            y = G_AB(x.to(device))
            for t, s in zip(y, chunk):
                save(t, s, "view")
        print(f"[translate] sketches -> views: {len(sketches)}", flush=True)

    win = _gaussian_window(device=device)
    out = {}
    for tag, samples, fwd, back in (
            ("sketch->view->sketch",
             [s for s in sketches if s.split == "test"], G_AB, G_BA),
            ("view->sketch->view",
             [s for s in views if s.split == "test"], G_BA, G_AB)):
        ssim_l, psnr_l = [], []
        for chunk, x in _batches(samples, size):
            x = x.to(device)
            rec = back(fwd(x))
            for i in range(x.shape[0]):
                ssim_l.append(_ssim(rec[i:i + 1], x[i:i + 1], win))
                psnr_l.append(_psnr(rec[i:i + 1], x[i:i + 1]))
        out[tag] = dict(ssim=float(np.mean(ssim_l)),
                        psnr=float(np.mean(psnr_l)), n=len(ssim_l))
        print(f"[quality] {tag}: SSIM={out[tag]['ssim']:.4f} "
              f"PSNR={out[tag]['psnr']:.3f} n={out[tag]['n']}", flush=True)

    gtag = os.path.basename(os.path.dirname(ckpt))
    import json
    with open(os.path.join(OUTPUT_ROOT, f"cyclegan_metrics_{gtag}.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------- encoder --
def train_encoder(modality, tag, epochs=None, batch=None, cbam=True,
                  pretrained=True, device=None):
    """Train one CBAM-ConvNeXt-T on real + CycleGAN-augmented data."""
    tr = build_augmented(modality, "train")
    va = subset_modality(build_samples("test"), modality)
    if not tr:
        raise RuntimeError(f"no training samples for modality '{modality}'")
    summarize(tr, f"train ({modality}, real+generated)")
    summarize(va, f"val   ({modality}, real only)")

    run_dir = os.path.join(OUTPUT_ROOT, tag)
    return fit(run_dir, num_classes=len(load_classes()), use_cbam=cbam,
               modality=modality, epochs=epochs or CFG["epochs"],
               batch_size=batch or CFG["batch_size"],
               train_samples=tr, val_samples=va, tag=tag,
               pretrained=pretrained,
               device=device or ("cuda" if torch.cuda.is_available() else "cpu"))


# ------------------------------------------------------------------- full --
def run_full_training(gan_epochs=200, gan_size=256, gan_base=64, gan_blocks=9,
                      gan_batch=1, gan_tag="fpn_sobel", gan_arch="fpn",
                      gan_edge="sobel", enc_epochs=100,
                      view_tag="view_aug", sketch_tag="sketch_aug",
                      cbam=True, pretrained=True, skip_gan=False,
                      skip_translate=False, identity_weight=5.0,
                      decay_start_ratio=0.5, gan_lr=2e-5):
    """Run the four steps in order and return a summary dict."""
    t0 = time.time()
    summary = {}

    # 1. CycleGAN
    if not skip_gan:
        summary["gan_dir"] = train_cyclegan(
            tag=gan_tag, arch=gan_arch, edge=gan_edge, epochs=gan_epochs,
            size=gan_size, base=gan_base, n_blocks=gan_blocks,
            batch=gan_batch, identity_weight=identity_weight,
            decay_start_ratio=decay_start_ratio, lr=gan_lr)
    else:
        summary["gan_dir"] = os.path.join(OUTPUT_ROOT, f"cyclegan_{gan_tag}")
        print(f"[full] skip gan, reuse {summary['gan_dir']}")

    ckpt = os.path.join(summary["gan_dir"], "final.pth")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"missing {ckpt}")

    # 2. translation + quality
    if not skip_translate:
        summary["gan_metrics"] = translate_and_score(ckpt)
    else:
        print("[full] skip translation, reuse outputs/translated")

    # 3. + 4. encoders
    summary["view_ckpt"] = train_encoder("view", view_tag, epochs=enc_epochs,
                                         cbam=cbam, pretrained=pretrained)
    summary["sketch_ckpt"] = train_encoder("sketch", sketch_tag,
                                           epochs=enc_epochs, cbam=cbam,
                                           pretrained=pretrained)

    summary["minutes"] = (time.time() - t0) / 60
    print("\n[full] training finished")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\nnext: python scripts/evaluate.py")
    return summary
