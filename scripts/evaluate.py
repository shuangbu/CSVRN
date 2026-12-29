# -*- coding: utf-8 -*-
"""Run the retrieval benchmark of the trained pipeline.

    python scripts/evaluate.py
    python scripts/evaluate.py --tag full100 --sketch-ckpt sketch_aug100/best.pth

Outputs ``outputs/retrieval_<tag>.json`` and ``.csv`` and prints the six
metrics (NN / FT / ST / E / DCG / mAP) for every branch and gallery.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from csvrn.retrieval import evaluate
from csvrn.paths import OUTPUT_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketch-ckpt",
                    default=os.path.join(OUTPUT_ROOT, "sketch_aug", "best.pth"))
    ap.add_argument("--view-ckpt",
                    default=os.path.join(OUTPUT_ROOT, "view_aug", "best.pth"))
    ap.add_argument("--gan-ckpt", default=os.path.join(
        OUTPUT_ROOT, "cyclegan_fpn_sobel", "final.pth"))
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    evaluate(args.sketch_ckpt, args.view_ckpt, args.gan_ckpt, tag=args.tag)


if __name__ == "__main__":
    main()
