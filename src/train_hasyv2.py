#!/usr/bin/env python3
"""
Train StrongCNN with K=369 on HASYv2 splits; images 32×uint8; normalization (pixel-128)/128.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader

from datasets.hasyv2 import HASYv2CSVDataset, hw_normalize_tensor
from models_hasy import StrongCNN

REPO_ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "hasyv2")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "hasyv2_cnn_model_strong.pth"
    )
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dropout-p", type=float, default=0.35)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--early-stop-patience", type=int, default=10)
    ap.add_argument("--log-csv", type=Path, default=REPO_ROOT / "train_hasyv2_log.csv")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


    d = args.data_dir
    map_json = d / "label_map.json"
    if not map_json.is_file():
        raise SystemExit(
            f"Missing {map_json}; run: python prepare_hasyv2.py --download"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    with open(map_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    num_classes = int(meta["num_classes"])

    train_tf = transforms.Compose(
        [
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            hw_normalize_tensor,
        ]
    )
    val_test_tf = hw_normalize_tensor
    ds_tr = HASYv2CSVDataset(d / "train.csv", map_json, transform=train_tf)
    ds_va = HASYv2CSVDataset(d / "val.csv", map_json, transform=val_test_tf)
    ds_te = HASYv2CSVDataset(d / "test.csv", map_json, transform=val_test_tf)

    train_loader = DataLoader(
        ds_tr,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        ds_va,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        ds_te,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = StrongCNN(num_classes=num_classes, dropout_p=args.dropout_p).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    best_sd = None
    bad_epochs = 0
    log_rows = []

    for epoch in range(args.epochs):
        model.train()
        correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            pred = logits.argmax(dim=1)
            total += y.size(0)
            correct += (pred == y).sum().item()
        train_acc = correct / max(1, total)

        model.eval()
        v_correct = v_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(dim=1)
                v_total += y.size(0)
                v_correct += (pred == y).sum().item()
        val_acc = v_correct / max(1, v_total)
        scheduler.step()
        log_rows.append(
            (epoch + 1, train_acc, val_acc, optimizer.param_groups[0]["lr"])
        )
        print(
            f"epoch {epoch+1}/{args.epochs} train_acc={100*train_acc:.2f}% "
            f"val_acc={100*val_acc:.2f}% lr={optimizer.param_groups[0]['lr']:.6f}"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.early_stop_patience:
                print(
                    f"early_stop at epoch {epoch+1}: "
                    f"no val improvement for {args.early_stop_patience} epochs"
                )
                break

    if best_sd is not None:
        model.load_state_dict(best_sd)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out, "best_val_acc=", 100 * best_acc)
    args.log_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log_csv, "w", encoding="utf-8") as f:
        f.write("epoch,train_acc,val_acc,lr\n")
        for e, tr, va, lr in log_rows:
            f.write(f"{e},{tr:.6f},{va:.6f},{lr:.8f}\n")
    print("saved log", args.log_csv)

    model.eval()
    t_correct = t_total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            t_total += y.size(0)
            t_correct += (pred == y).sum().item()
    print(f"test_acc={100 * t_correct / max(1, t_total):.2f}%")


if __name__ == "__main__":
    main()
