# -*- coding: utf-8 -*-
"""Environment smoke test (no dataset required)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from csvrn import cyclegan as cg
from csvrn.metrics import self_test as metrics_self_test
from csvrn.models import ConvNeXtT


def main():
    print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")

    print("\n[1/3] retrieval metrics")
    metrics_self_test()

    print("\n[2/3] ConvNeXt-T (+CBAM) forward")
    for use_cbam in (False, True):
        model = ConvNeXtT(num_classes=42, use_cbam=use_cbam).eval()
        n = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            x = torch.randn(2, 3, 224, 224)
            logits, feat = model(x), model(x, return_features=True)
        assert logits.shape == (2, 42) and feat.shape == (2, 768)
        print(f"  cbam={use_cbam} params={n / 1e6:.2f}M "
              f"logits={tuple(logits.shape)} features={tuple(feat.shape)}")

    print("\n[3/3] improved CycleGAN modules")
    cg.self_test()
    print("\nall self tests passed.")


if __name__ == "__main__":
    main()
