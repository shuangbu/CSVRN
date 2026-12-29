# -*- coding: utf-8 -*-
"""Retrieval accuracy evaluation of the full CSVRN pipeline.

Query   : hand-drawn sketch.
Gallery : one entry per CAD model (averaged features of that model).
Branches: sketch encoder  vs.  view encoder (optionally on G(sketch)).
Fusion  : d = w * d_sketch + (1 - w) * d_view,  w = mAP_s / (mAP_s + mAP_v).

Reported metrics: NN / FT / ST / E / DCG / mAP (see :mod:`csvrn.metrics`).
Two galleries are evaluated:

  ``real``      only real images of each model  (headline, no leakage)
  ``real+gen``  real + CycleGAN images; contains G(query sketch) of every
                model, so the query has a near-duplicate in the gallery
                (optimistic, kept only for reference)
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from . import cyclegan as cg
from .data import build_samples, build_translated, make_loader
from .engine import extract_features
from .metrics import (cosine_distance, joint_distance, l2norm,
                      metrics_from_distance, weight_from_map)
from .models import ConvNeXtT
from .paths import OUTPUT_ROOT, load_classes

GROUPS = ["NN", "FT", "ST", "E", "DCG", "mAP"]
IM_MEAN = (0.485, 0.456, 0.406)
IM_STD = (0.229, 0.224, 0.225)


def _resolve_ckpt(path, default_rel):
    if not path:
        return os.path.join(OUTPUT_ROOT, *default_rel.split("/"))
    if os.path.isabs(path) or os.path.exists(path):
        return path
    cand = os.path.join(OUTPUT_ROOT, *path.split("/"))
    return cand if os.path.exists(cand) else path


def _load_encoder(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu")
    model = ConvNeXtT(num_classes=len(load_classes()),
                      use_cbam=ck.get("cbam", True))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    print(f"[eval] {ckpt} ep{ck.get('epoch')} top1={ck.get('top1'):.4f}",
          flush=True)
    return model


def _load_gan(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu")
    a = ck["args"]
    G = cg.FPNGenerator(n_blocks=a["n_blocks"], base=a["base"],
                        fpn_ch=a["base"] * 2,
                        use_fpn=(a["arch"] == "fpn")).to(device).eval()
    G.load_state_dict(ck["G_AB"])
    print(f"[eval] G(sketch->view) {ckpt} epoch={ck['epoch']} size={a['size']}",
          flush=True)
    return G, a["size"]


@torch.no_grad()
def _transform_queries(G, size, samples, out_size, device, bs=16):
    tf_raw = transforms.ToTensor()
    tf_norm = transforms.Normalize(IM_MEAN, IM_STD)
    out = []
    for i in range(0, len(samples), bs):
        chunk = samples[i:i + bs]
        xs = []
        for s in chunk:
            img = Image.open(s.path).convert("RGB").resize(
                (size, size), Image.BICUBIC)
            xs.append(tf_raw(img) * 2 - 1)
        y = G(torch.stack(xs).to(device))
        y = (y.clamp(-1, 1) + 1) / 2
        y = F.interpolate(y, size=(out_size, out_size), mode="bicubic",
                          align_corners=False)
        out.append(tf_norm(y).cpu())
    return torch.cat(out)


def _per_model(feats, samples):
    buckets = {}
    for f, s in zip(feats, samples):
        buckets.setdefault(s.model_key, []).append(f)
    return {k: np.mean(v, axis=0) for k, v in buckets.items()}


def _stack(means, keys):
    return l2norm(np.stack([means[k] for k in keys]))


def _fmt(res):
    return "  ".join(f"{k}={res[k]:.3f}" for k in GROUPS)


@torch.no_grad()
def evaluate(sketch_ckpt=None, view_ckpt=None, gan_ckpt=None, tag="full",
             device=None, save=True):
    """Run the retrieval benchmark and return the metrics dict."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sketch_ckpt = _resolve_ckpt(sketch_ckpt, "sketch_aug/best.pth")
    view_ckpt = _resolve_ckpt(view_ckpt, "view_aug/best.pth")
    gan_ckpt = _resolve_ckpt(gan_ckpt, "cyclegan_fpn_sobel/final.pth")
    for p in (sketch_ckpt, view_ckpt, gan_ckpt):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"missing {p}; run scripts/train.py first or pass the path")

    sk = _load_encoder(sketch_ckpt, device)
    vw = _load_encoder(view_ckpt, device)
    G, gsize = _load_gan(gan_ckpt, device)

    all_s = build_samples("train") + build_samples("test")
    real_sk = [s for s in all_s if s.modality == "sketch"]
    real_vw = [s for s in all_s if s.modality == "view"]
    gen_sk = build_translated("sketch", "train") + build_translated("sketch", "test")
    gen_vw = build_translated("view", "train") + build_translated("view", "test")
    print(f"[eval] real sketch={len(real_sk)} view={len(real_vw)} | "
          f"generated sketch={len(gen_sk)} view={len(gen_vw)}", flush=True)

    def feats(model, samples):
        return extract_features(
            model, make_loader(samples, False, batch_size=64, shuffle=False),
            device)[0]

    f_sk_real = feats(sk, real_sk)
    f_sk_gen = feats(sk, gen_sk) if gen_sk else np.zeros((0, f_sk_real.shape[1]))
    f_vw_real = feats(vw, real_vw)
    f_vw_gen = feats(vw, gen_vw) if gen_vw else np.zeros((0, f_vw_real.shape[1]))
    f_vw_raw = feats(vw, real_sk)

    q = _transform_queries(G, gsize, real_sk, 224, device)
    f_vw_g = []
    for i in range(0, len(q), 64):
        xb = q[i:i + 64].to(device, non_blocking=True,
                            memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f_vw_g.append(vw(xb, return_features=True).float().cpu().numpy())
    f_vw_g = np.concatenate(f_vw_g)

    galleries = {
        "real": (_per_model(f_sk_real, real_sk),
                 _per_model(f_vw_real, real_vw)),
        "real+gen": (_per_model(np.concatenate([f_sk_real, f_sk_gen]),
                                real_sk + gen_sk),
                     _per_model(np.concatenate([f_vw_real, f_vw_gen]),
                                real_vw + gen_vw)),
    }

    qk = np.array([s.model_key for s in real_sk])
    ql = np.array([s.label for s in real_sk])
    is_test = np.array([s.split == "test" for s in real_sk])

    results = {}
    for gname, (gs, gv) in galleries.items():
        keys = sorted(set(gs) & set(gv))
        label_of = {s.model_key: s.label for s in real_sk}
        g_labels = np.array([label_of[k] for k in keys])
        G_s, G_v = _stack(gs, keys), _stack(gv, keys)
        print(f"\n=== gallery '{gname}': {len(keys)} models", flush=True)

        for pname, sel in (("all", np.ones(len(real_sk), bool)),
                           ("test", is_test)):
            d_s = cosine_distance(f_sk_real[sel], G_s)
            d_raw = cosine_distance(f_vw_raw[sel], G_v)
            d_g = cosine_distance(f_vw_g[sel], G_v)
            r_s = metrics_from_distance(d_s, ql[sel], g_labels, qk[sel], keys)
            r_raw = metrics_from_distance(d_raw, ql[sel], g_labels, qk[sel], keys)
            r_g = metrics_from_distance(d_g, ql[sel], g_labels, qk[sel], keys)
            w = weight_from_map(r_s["mAP"], r_g["mAP"])
            r_j = metrics_from_distance(joint_distance(d_s, d_g, w),
                                        ql[sel], g_labels, qk[sel], keys)
            print(f"--- {pname}: {r_s['n_queries']} queries")
            for nm, r in (("sketch-only", r_s), ("view-only (no G)", r_raw),
                          ("view-only (G)", r_g), (f"joint w={w:.3f}", r_j)):
                print(f"  {nm:20s} {_fmt(r)}", flush=True)
            results.setdefault(gname, {})[pname] = dict(
                sketch_only=r_s, view_no_g=r_raw, view_with_g=r_g, joint=r_j,
                w=w, n_queries=r_s["n_queries"], n_gallery=len(keys))

    for pn in ("all", "test"):
        results[pn] = results["real"][pn]

    if save:
        os.makedirs(OUTPUT_ROOT, exist_ok=True)
        with open(os.path.join(OUTPUT_ROOT, f"retrieval_{tag}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        with open(os.path.join(OUTPUT_ROOT, f"retrieval_{tag}.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w_ = csv.writer(f)
            w_.writerow(["gallery", "protocol", "variant", *GROUPS])
            for gn in ("real", "real+gen"):
                for pn in ("all", "test"):
                    for vn in ("sketch_only", "view_no_g", "view_with_g",
                               "joint"):
                        v = results[gn][pn][vn]
                        w_.writerow([gn, pn, vn,
                                     *[f"{v[g]:.4f}" for g in GROUPS]])
        print(f"\n[eval] -> outputs/retrieval_{tag}.json / .csv", flush=True)
    return results
