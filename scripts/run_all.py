# -*- coding: utf-8 -*-
"""One command: train the whole CSVRN pipeline, then report retrieval accuracy.

    python scripts/run_all.py                # settings of the paper
    python scripts/run_all.py --skip-gan --skip-translate    # evaluation only
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from csvrn.pipeline import run_full_training
from csvrn.retrieval import evaluate
from csvrn.paths import OUTPUT_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gan-epochs", type=int, default=200)
    ap.add_argument("--gan-size", type=int, default=256)
    ap.add_argument("--gan-base", type=int, default=64)
    ap.add_argument("--gan-blocks", type=int, default=9)
    ap.add_argument("--gan-batch", type=int, default=1)
    ap.add_argument("--gan-lr", type=float, default=2e-5)
    ap.add_argument("--gan-tag", default="fpn_sobel")
    ap.add_argument("--gan-arch", choices=["fpn", "plain"], default="fpn")
    ap.add_argument("--gan-edge", choices=["sobel", "none"], default="sobel")
    ap.add_argument("--identity-weight", type=float, default=5.0)
    ap.add_argument("--decay-start", type=float, default=0.5)
    ap.add_argument("--enc-epochs", type=int, default=100)
    ap.add_argument("--view-tag", default="view_aug")
    ap.add_argument("--sketch-tag", default="sketch_aug")
    ap.add_argument("--no-cbam", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--skip-gan", action="store_true")
    ap.add_argument("--skip-translate", action="store_true")
    ap.add_argument("--tag", default="full", help="suffix of the retrieval result files")
    args = ap.parse_args()

    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    run_full_training(
        gan_epochs=args.gan_epochs, gan_size=args.gan_size,
        gan_base=args.gan_base, gan_blocks=args.gan_blocks,
        gan_batch=args.gan_batch, gan_tag=args.gan_tag,
        gan_arch=args.gan_arch, gan_edge=args.gan_edge,
        identity_weight=args.identity_weight,
        decay_start_ratio=args.decay_start, gan_lr=args.gan_lr,
        enc_epochs=args.enc_epochs, view_tag=args.view_tag,
        sketch_tag=args.sketch_tag, cbam=not args.no_cbam,
        pretrained=not args.no_pretrained,
        skip_gan=args.skip_gan, skip_translate=args.skip_translate)

    evaluate(os.path.join(OUTPUT_ROOT, args.sketch_tag, "best.pth"),
             os.path.join(OUTPUT_ROOT, args.view_tag, "best.pth"),
             os.path.join(OUTPUT_ROOT, f"cyclegan_{args.gan_tag}", "final.pth"),
             tag=args.tag)


if __name__ == "__main__":
    main()
