# -*- coding: utf-8 -*-
"""Training / evaluation loops and feature extraction."""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .data import build_samples, make_loader, subset_modality
from .models import ConvNeXtT, load_imagenet_weights
from .paths import CFG


def build_model(use_cbam, num_classes, pretrained=True, drop_path_rate=0.1):
    model = ConvNeXtT(num_classes=num_classes, use_cbam=use_cbam,
                      drop_path_rate=drop_path_rate)
    info = None
    if pretrained:
        from .paths import PRETRAIN_CONVNEXT
        info = load_imagenet_weights(model, PRETRAIN_CONVNEXT)
    return model, info


def cosine_lr(step, total_steps, warmup_steps, base_lr, min_lr=0.0):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    p = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * p))


def train_one_epoch(model, loader, optimizer, device, epoch, amp_dtype,
                    log_every=40):
    model.train()
    crit = nn.CrossEntropyLoss()
    n = len(loader)
    run_loss, correct, seen = 0.0, 0, 0
    t0 = time.time()

    for it, (imgs, labels, _) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True,
                       memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(imgs)
            loss = crit(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = imgs.size(0)
        run_loss += loss.item() * bs
        correct += (logits.argmax(1) == labels).sum().item()
        seen += bs

        if log_every and (it + 1) % log_every == 0:
            speed = seen / (time.time() - t0)
            print(f"  ep{epoch:03d} it{it + 1:04d}/{n} "
                  f"loss={run_loss / seen:.4f} acc={correct / seen:.3f} "
                  f"{speed:.0f} img/s", flush=True)

    return run_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, topk=(1, 5)):
    model.eval()
    crit = nn.CrossEntropyLoss()
    n, loss_sum = 0, 0.0
    top = {k: 0 for k in topk}
    for imgs, labels, _ in loader:
        imgs = imgs.to(device, non_blocking=True,
                       memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(imgs)
            loss = crit(logits, labels)
        bs = imgs.size(0)
        loss_sum += loss.item() * bs
        n += bs
        maxk = max(topk)
        _, pred = logits.topk(maxk, 1, True, True)
        pred = pred.t()
        hit = pred.eq(labels.view(1, -1).expand_as(pred))
        for k in topk:
            top[k] += hit[:k].any(0).sum().item()
    return loss_sum / n, {k: v / n for k, v in top.items()}


def fit(run_dir, num_classes, use_cbam, modality="mixed", epochs=None,
        batch_size=None, lr=None, subset=None, device="cuda", tag="run",
        train_samples=None, val_samples=None, pretrained=True):
    """Train one extractor for one modality and return the best checkpoint."""
    cfg = dict(CFG)
    cfg["epochs"] = epochs or cfg["epochs"]
    cfg["batch_size"] = batch_size or cfg["batch_size"]
    cfg["lr"] = lr or cfg["lr"]

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    tr = train_samples if train_samples is not None else \
        subset_modality(build_samples("train"), modality)
    va = val_samples if val_samples is not None else \
        subset_modality(build_samples("test"), modality)
    cfg["n_generated"] = sum(s.source == "generated" for s in tr)
    if subset:
        rng = np.random.default_rng(0)
        tr = [tr[i] for i in rng.choice(len(tr), size=min(subset, len(tr)),
                                        replace=False)]
        va = [va[i] for i in rng.choice(len(va),
                                        size=min(max(subset // 4, 16), len(va)),
                                        replace=False)]

    train_loader = make_loader(tr, True, batch_size=cfg["batch_size"])
    val_loader = make_loader(va, False, batch_size=cfg["batch_size"] * 2,
                             shuffle=False)

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, ck_info = build_model(use_cbam, num_classes, pretrained=pretrained)
    model.to(device).to(memory_format=torch.channels_last)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{tag}] modality={modality} params={n_param / 1e6:.2f}M "
          f"cbam={use_cbam} train={len(tr)} val={len(va)} "
          f"epochs={cfg['epochs']} bs={cfg['batch_size']}", flush=True)

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=cfg["betas"])

    steps_per_epoch = max(len(train_loader), 1)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]

    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**cfg, "modality": modality, "cbam": use_cbam,
                   "train_size": len(tr), "val_size": len(va),
                   "params": n_param,
                   "loaded_tensors": (ck_info or {}).get("loaded")}, f, indent=2)

    log_path = os.path.join(run_dir, "train_log.csv")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("epoch,lr,train_loss,train_acc,val_loss,top1,top5,elapsed_s\n")

    best_acc, best_path = -1.0, os.path.join(run_dir, "best.pth")
    step, t_start = 0, time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        for g in optimizer.param_groups:
            g["lr"] = cosine_lr(step, total_steps, warmup_steps, cfg["lr"])
        lr_now = optimizer.param_groups[0]["lr"]

        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer,
                                          device, epoch, amp_dtype)
        step += steps_per_epoch
        va_loss, top = evaluate(model, val_loader, device, amp_dtype)

        el = time.time() - t_start
        print(f"[{tag}] ep{epoch:03d} lr={lr_now:.5f} "
              f"train {tr_loss:.4f}/{tr_acc:.3f} | val {va_loss:.4f} "
              f"top1={top[1]:.4f} top5={top[5]:.4f} | {el / 60:.1f} min",
              flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{lr_now:.6f},{tr_loss:.5f},{tr_acc:.5f},"
                    f"{va_loss:.5f},{top[1]:.5f},{top[5]:.5f},{el:.1f}\n")

        blob = {"model": model.state_dict(), "epoch": epoch,
                "top1": top[1], "cfg": cfg, "cbam": use_cbam,
                "modality": modality}
        torch.save(blob, os.path.join(run_dir, "last.pth"))
        if top[1] > best_acc:
            best_acc = top[1]
            torch.save(blob, best_path)
            print(f"[{tag}] new best top1={best_acc:.4f} @ep{epoch}", flush=True)

    print(f"[{tag}] done. best top1={best_acc:.4f} -> {best_path}", flush=True)
    return best_path


@torch.no_grad()
def extract_features(model, loader, device, amp_dtype=torch.bfloat16):
    model.eval()
    feats, labels, idxs = [], [], []
    for imgs, y, idx in loader:
        imgs = imgs.to(device, non_blocking=True,
                       memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            f = model(imgs, return_features=True)
        feats.append(f.float().cpu().numpy())
        labels.append(y.numpy())
        idxs.append(idx.numpy())
    return (np.concatenate(feats), np.concatenate(labels),
            np.concatenate(idxs))
