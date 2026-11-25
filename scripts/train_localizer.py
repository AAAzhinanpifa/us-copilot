"""用公开 BUS-BRA 训练轻量免提示乳腺超声分割定位器（冷启动，不是临床模型）。

按 Case（患者）划分训练/验证；验证集不参与模型选择之外的训练。
输出 models/localizer/last.pt、best.pt 与验证 JSON。图像/权重均 gitignore。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core.localizer_model import Localizer


class BusDataset(Dataset):
    def __init__(self, root, ids, size=256, augment=False):
        self.root, self.ids, self.size, self.augment = Path(root), ids, size, augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        stem = self.ids[idx]
        image = cv2.imread(str(self.root / "Images" / f"bus_{stem}.png"), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(self.root / "Masks" / f"mask_{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(stem)
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            if np.random.random() < 0.5:
                image, mask = cv2.flip(image, 1), cv2.flip(mask, 1)
            if np.random.random() < 0.5:
                image, mask = cv2.flip(image, 0), cv2.flip(mask, 0)
            image = np.clip(image.astype(np.float32) * np.random.uniform(0.8, 1.2)
                            + np.random.uniform(-15, 15), 0, 255).astype(np.uint8)
        x = torch.from_numpy(image.astype(np.float32) / 255.0)[None]
        x = (x - 0.5) / 0.25
        y = torch.from_numpy((mask > 127).astype(np.float32))
        return x, y


def dice_loss(logits, target):
    probs = torch.sigmoid(logits)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    intersection = (probs * target).sum(dim=(1, 2))
    union = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    return bce + (1 - (2 * intersection + 1) / (union + 1)).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    dices, losses = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(dice_loss(logits, y).item())
        p = torch.sigmoid(logits) > 0.5
        d = ((2 * (p * y).sum(dim=(1, 2)) + 1) /
             (p.sum(dim=(1, 2)) + y.sum(dim=(1, 2)) + 1))
        dices.extend(d.cpu().tolist())
    return {"dice": float(np.mean(dices)), "loss": float(np.mean(losses)), "n": len(dices)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/public/BUSBRA"))
    ap.add_argument("--out", type=Path, default=Path("models/localizer"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--train-cases", type=int, default=100)
    ap.add_argument("--val-cases", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    meta = pd.read_csv(args.data / "bus_data.csv")
    cases = np.array(sorted(meta.Case.unique()))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(cases)
    val_cases = set(cases[:args.val_cases].tolist())
    train_cases = set(cases[args.val_cases:args.val_cases + args.train_cases].tolist())
    train_ids = meta.loc[meta.Case.isin(train_cases), "ID"].str.removeprefix("bus_").tolist()
    val_ids = meta.loc[meta.Case.isin(val_cases), "ID"].str.removeprefix("bus_").tolist()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    train = DataLoader(BusDataset(args.data, train_ids, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val = DataLoader(BusDataset(args.data, val_ids), batch_size=args.batch_size, num_workers=0)
    model = Localizer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    args.out.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    print(json.dumps({"device": device, "train_images": len(train_ids), "val_images": len(val_ids),
                      "train_cases": len(train_cases), "val_cases": len(val_cases)}, ensure_ascii=False), flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        losses = []
        for x, y in train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = dice_loss(model(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        metrics = evaluate(model, val, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "seconds": round(time.time() - start, 1), **metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        payload = {"model": model.state_dict(), "format": "localizer_mobilenetv3small_v1",
                   "size": 256, "mean": 0.5, "std": 0.25, "epoch": epoch,
                   "val": metrics, "dataset": "BUS-BRA (CC BY 4.0)", "seed": args.seed}
        torch.save(payload, args.out / "last.pt")
        if metrics["dice"] > best:
            best = metrics["dice"]
            torch.save(payload, args.out / "best.pt")
    (args.out / "training.json").write_text(json.dumps(
        {"history": history, "best_val_dice": best, "train_cases": sorted(train_cases),
         "val_cases": sorted(val_cases)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
