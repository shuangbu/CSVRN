# -*- coding: utf-8 -*-
"""Central configuration: paths and hyper-parameters.

All paths are resolved from environment variables so the repository is
portable; when a variable is unset a directory **relative to the repository
root** is used.  Nothing here is machine specific.

    CSVRN_DATA_ROOT   dataset root    (default: ./data/datasets)
    CSVRN_DATAS_DIR   auxiliary files (default: ./data/datas)
    CSVRN_OUTPUT_DIR  experiment output dir (default: ./outputs)
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve(env_name, default_rel):
    value = os.environ.get(env_name)
    path = os.path.expanduser(value) if value else os.path.join(
        PROJECT_ROOT, default_rel)
    return os.path.abspath(path)


DATA_ROOT = _resolve("CSVRN_DATA_ROOT", os.path.join("data", "datasets"))
DATAS_DIR = _resolve("CSVRN_DATAS_DIR", os.path.join("data", "datas"))
OUTPUT_ROOT = _resolve("CSVRN_OUTPUT_DIR", "outputs")

PRETRAIN_CONVNEXT = os.path.join(
    DATAS_DIR, "convnext-tiny_3rdparty_32xb128_in1k_20220124-18abde00.pth")
PRETRAIN_RESNET = os.path.join(
    DATAS_DIR, "resnet50_8xb32_in1k_20210831-ea4938fc.pth")
ANNOTATIONS = os.path.join(DATAS_DIR, "annotations.txt")

# ---------------------------------------------------------------- train ----
# Feature-extraction defaults (Section 5.3): AdamW, betas (0.9, 0.999),
# lr 0.002, batch 32, 100 epochs, weight decay 0.05, 3-epoch linear warmup,
# cosine annealing.
CFG = dict(
    img_size=224,
    batch_size=32,
    epochs=100,
    lr=0.002,
    weight_decay=0.05,
    betas=(0.9, 0.999),
    warmup_epochs=3,
    num_workers=0,          # multi-process loading is optional; 0 is portable
    seed=42,
    label_smooth=0.0,
    # 3.5.1: RandAugment + random crop + flip + random erasing
    randaug_num_ops=2,
    randaug_magnitude=9,
    rrc_scale=(0.5, 1.0),
    erase_prob=0.25,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


_CLASS_CACHE = None


def load_classes():
    """Return class names in label order.

    Reads ``datas/annotations.txt`` when present.  If it is missing, the class
    names are inferred from the folder names of ``datasets/train1`` (sorted, so
    labels are stable), which lets the pipeline run with nothing but the two
    image folders.
    """
    global _CLASS_CACHE
    if _CLASS_CACHE is not None:
        return _CLASS_CACHE

    if os.path.exists(ANNOTATIONS):
        names = []
        with open(ANNOTATIONS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                name, idx = line.rsplit(None, 1)
                names.append((int(idx), name))
        names.sort()
        _CLASS_CACHE = [n for _, n in names]
        return _CLASS_CACHE

    root = os.path.join(DATA_ROOT, "train1")
    if os.path.isdir(root):
        names = sorted(d for d in os.listdir(root)
                       if os.path.isdir(os.path.join(root, d)))
        print(f"[paths] {ANNOTATIONS} not found; inferred {len(names)} classes "
              f"from {root}")
        _CLASS_CACHE = names
        return _CLASS_CACHE

    raise FileNotFoundError(
        f"neither {ANNOTATIONS} nor {root} exists; check CSVRN_DATA_ROOT / "
        f"CSVRN_DATAS_DIR")
