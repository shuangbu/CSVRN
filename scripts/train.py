# -*- coding: utf-8 -*-
"""Full CSVRN training: style transfer -> translation -> view encoder -> sketch encoder.

    python scripts/train.py                 # settings of the paper
    python scripts/train.py --skip-gan --skip-translate    # re-train encoders only
    python scripts/train.py --no-cbam                       # ablation

Outputs (under $CSVRN_OUTPUT_DIR):
    cyclegan_<tag>/{final.pth, gan_log.csv, samples_ep*.png}
    translated/{sketch,view}/{train,test}/<class>/*.png
    cyclegan_metrics_<tag>.json
    <view-tag>/best.pth
    <sketch-tag>/best.pth
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from csvrn.pipeline import run_full_training


def main():
    ap = argparse.ArgumentParser()
    # ---- cross-modal style transfer (Section 4.1) ----
    ap.add_argument("--gan-epochs", type=int, default=200)
    ap.add_argument("--gan-size", type=int, default=256)
    ap.add_argument("--gan-base", type=int, default=64)
    ap.add_argument("--gan-blocks", type=int, default=9)
    ap.add_argument("--gan-batch", type=int, default=1)
    ap.add_argument("--gan-lr", type=float, default=2e-5)
    ap.add_argument("--gan-tag", default="fpn_sobel")
    ap.add_argument("--gan-arch", choices=["fpn", "plain"], default="fpn",
                    help="fpn = improved generator; plain = baseline (ablation)")
    ap.add_argument("--gan-edge", choices=["sobel", "none"], default="sobel",
                    help="sobel = edge enhancement loss; none = ablation")
    ap.add_argument("--identity-weight", type=float, default=5.0,
                    help="alpha in Eq. 2 (identity loss weight)")
    ap.add_argument("--decay-start", type=float, default=0.5,
                    help="fraction of epochs after which the LR decays linearly "
                         "(epoch 100 of 200)")
    # ---- feature extraction (Section 4.2) ----
    ap.add_argument("--enc-epochs", type=int, default=100)
    ap.add_argument("--view-tag", default="view_aug")
    ap.add_argument("--sketch-tag", default="sketch_aug")
    ap.add_argument("--no-cbam", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    # ---- resume ----
    ap.add_argument("--skip-gan", action="store_true")
    ap.add_argument("--skip-translate", action="store_true")
    args = ap.parse_args()

    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    run_full_training(
        gan_epochs=args.gan_epochs, gan_size=args.gan_size,
        gan_base=args.gan_base, gan_blocks=args.gan_blocks,
        gan_batch=args.gan_batch, gan_tag=args.gan_tag,
        gan_arch=args.gan_arch, gan_edge=args.gan_edge,
        identity_weight=args.identity_weight,
        decay_start_ratio=args.decay_start,
        gan_lr=args.gan_lr,
        enc_epochs=args.enc_epochs, view_tag=args.view_tag,
        sketch_tag=args.sketch_tag, cbam=not args.no_cbam,
        pretrained=not args.no_pretrained,
        skip_gan=args.skip_gan, skip_translate=args.skip_translate)


if __name__ == "__main__":
    main()
