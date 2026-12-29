# -*- coding: utf-8 -*-
"""Dataset indexing, transforms and a thread-based prefetcher.

"""
import os
import queue
import re
import threading
from dataclasses import dataclass

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .paths import (CFG, DATA_ROOT, IMAGENET_MEAN, IMAGENET_STD, OUTPUT_ROOT,
                    load_classes)

VIEW_RE = re.compile(r"^(?P<name>.+?) (?P<model>\d+)\.(?P<view>\d+)_fake\.png$")
SKETCH_RE = re.compile(r"^(?P<name>.+?)_(?P<model>\d+)\.png$")

SPLIT_DIRS = {"train": "train1", "test": "test1"}
MODALITIES = ("sketch", "view")


@dataclass
class Sample:
    path: str
    label: int
    cls_name: str
    model_idx: int
    view_idx: int      # -1 for a hand-drawn sketch
    modality: str      # 'sketch' | 'view'
    split: str
    source: str = "real"   # 'real' | 'generated' (CycleGAN output)

    @property
    def model_key(self):
        return f"{self.cls_name}#{self.model_idx}"


def _norm(s):
    return re.sub(r"\s+", " ", s.strip()).lower()


def _class_lookup():
    names = load_classes()
    return {_norm(n): i for i, n in enumerate(names)}


def build_samples(split="train"):
    assert split in SPLIT_DIRS, split
    root = os.path.join(DATA_ROOT, SPLIT_DIRS[split])
    lookup = _class_lookup()

    samples, unknown = [], []
    for cls_dir in sorted(os.listdir(root)):
        cls_path = os.path.join(root, cls_dir)
        if not os.path.isdir(cls_path):
            continue
        label = lookup.get(_norm(cls_dir))
        if label is None:
            unknown.append(cls_dir)
            continue
        for fn in sorted(os.listdir(cls_path)):
            if not fn.lower().endswith(".png"):
                continue
            path = os.path.join(cls_path, fn)
            m = VIEW_RE.match(fn)
            if m:
                samples.append(Sample(path, label, cls_dir, int(m["model"]),
                                      int(m["view"]), "view", split))
                continue
            m = SKETCH_RE.match(fn)
            if m:
                samples.append(Sample(path, label, cls_dir, int(m["model"]),
                                      -1, "sketch", split))
                continue
            unknown.append(fn)

    if unknown:
        print(f"[data] WARNING {len(unknown)} unmatched entries, e.g. {unknown[:5]}")
    return samples


def subset_modality(samples, modality):
    if modality == "mixed":
        return list(samples)
    assert modality in MODALITIES, modality
    return [s for s in samples if s.modality == modality]


def build_translated(modality, split):
    """CycleGAN-produced images of one modality.

    ``modality='sketch'`` -> images generated from views, stored under
    outputs/translated/sketch/<split>/ and named after the source view.
    ``modality='view'``   -> images generated from sketches, named after the
    source sketch.
    """
    assert modality in MODALITIES and split in SPLIT_DIRS
    root = os.path.join(OUTPUT_ROOT, "translated", modality, split)
    if not os.path.isdir(root):
        return []
    lookup = _class_lookup()
    samples = []
    for cls_dir in sorted(os.listdir(root)):
        cls_path = os.path.join(root, cls_dir)
        if not os.path.isdir(cls_path):
            continue
        label = lookup.get(_norm(cls_dir))
        if label is None:
            continue
        for fn in sorted(os.listdir(cls_path)):
            if not fn.lower().endswith(".png"):
                continue
            path = os.path.join(cls_path, fn)
            if modality == "sketch":          # source = view name
                m = VIEW_RE.match(fn)
                if not m:
                    continue
                samples.append(Sample(path, label, cls_dir, int(m["model"]),
                                      int(m["view"]), modality, split,
                                      "generated"))
            else:                              # source = sketch name
                m = SKETCH_RE.match(fn)
                if not m:
                    continue
                samples.append(Sample(path, label, cls_dir, int(m["model"]),
                                      -1, modality, split, "generated"))
    return samples


def build_augmented(modality, split="train"):
    """Real images of ``modality`` plus the CycleGAN images that belong to
    the same source split (train stays train, test stays test)."""
    real = subset_modality(build_samples(split), modality)
    gen = build_translated(modality, split)
    return real + gen


def summarize(samples, tag=""):
    n_v = sum(s.modality == "view" for s in samples)
    n_s = len(samples) - n_v
    models = {s.model_key for s in samples}
    print(f"[data] {tag}: {len(samples)} images | sketch={n_s} view={n_v} | "
          f"models={len(models)} classes={len({s.label for s in samples})}")
    return dict(total=len(samples), sketch=n_s, view=n_v,
                models=len(models))


class SketchDataset(Dataset):
    """Applies the augmentation pipeline described in Section 5.3."""

    def __init__(self, samples, train=True, img_size=None, rrc_scale=None,
                 randaug=True):
        self.samples = samples
        size = img_size or CFG["img_size"]
        mean, std = IMAGENET_MEAN, IMAGENET_STD

        if train:
            ops = [
                transforms.RandomResizedCrop(
                    size, scale=rrc_scale or CFG["rrc_scale"],
                    ratio=(3 / 4, 4 / 3), antialias=True),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
            if randaug:
                ops.append(transforms.RandAugment(
                    num_ops=CFG["randaug_num_ops"],
                    magnitude=CFG["randaug_magnitude"]))
            ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
            if CFG["erase_prob"] > 0:
                ops.append(transforms.RandomErasing(
                    p=CFG["erase_prob"], scale=(0.02, 0.15),
                    ratio=(0.3, 3.3)))
            self.tf = transforms.Compose(ops)
        else:
            self.tf = transforms.Compose([
                transforms.Resize(int(size * 256 / 224), antialias=True),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        return self.tf(img), s.label, i


class PrefetchLoader:
    """Thread prefetch: multiprocessing workers are unavailable in this
    sandbox (named pipes are blocked), so overlap I/O with GPU compute.

    A fresh producer thread is started on every ``__iter__`` so the wrapper
    can be reused across epochs (a loader that could only be iterated once
    deadlocks on the second epoch).
    """

    def __init__(self, loader, depth=2):
        self.loader = loader
        self.depth = depth

    def __iter__(self):
        q = queue.Queue(maxsize=self.depth)

        def produce():
            try:
                for batch in self.loader:
                    q.put(batch)
            finally:
                q.put(None)

        threading.Thread(target=produce, daemon=True).start()
        while True:
            item = q.get()
            if item is None:
                break
            yield item
            del item

    def __len__(self):
        return len(self.loader)


def make_loader(samples, train, batch_size=None, shuffle=None, prefetch=True):
    ds = SketchDataset(samples, train=train)
    bs = batch_size or CFG["batch_size"]
    sh = train if shuffle is None else shuffle
    loader = torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=sh, num_workers=0,
        pin_memory=True, drop_last=train)
    return PrefetchLoader(loader) if prefetch else loader
