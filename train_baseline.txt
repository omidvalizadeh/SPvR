import os
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.data_loader import get_dataloaders
from src.models.resnet import get_resnet18_cifar


# ----------------------------
# Config
# ----------------------------
@dataclass
class TrainConfig:
    # data
    data_dir: str = "./data"
    batch_size: int = 128
    num_workers: int | None = None  # None => auto (Windows=0, Linux=2)

    # train
    epochs: int = 200
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4

    # scheduler
    t_max: int = 200  # CosineAnnealingLR T_max

    # checkpoints
    ckpt_dir: str = "checkpoints/baseline"
    best_name: str = "best.pth"
    last_name: str = "last.pth"
    resume_path: str | None = None  # اگر None باشد، خودکار last.pth را اگر وجود داشت می‌خواند

    # misc
    seed: int = 42
    print_every: int = 1  # هر چند epoch یک بار print


def seed_everything(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # توجه: برای reproducibility کامل‌تر می‌شود تنظیمات cudnn را هم محدود کرد
    # اما معمولاً برای سرعت بهتر دست نمی‌زنیم.


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------
# Checkpoint helpers
# ----------------------------
def save_checkpoint(path: str, payload: dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str, map_location: str):
    return torch.load(path, map_location=map_location)


def find_auto_resume_path(cfg: TrainConfig) -> str | None:
    last_path = os.path.join(cfg.ckpt_dir, cfg.last_name)
    if os.path.isfile(last_path):
        return last_path
    return None


# ----------------------------
# Train/Eval
# ----------------------------
@torch.no_grad()
def evaluate(model, dataloader, device: str) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in dataloader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(dim=1)
        total += y.size(0)
        correct += (pred == y).sum().item()
    return 100.0 * correct / total


def train_one_epoch(model, dataloader, optimizer, criterion, device: str):
    model.train()
    running_loss = 0.0
    correct, total = 0, 0

    loop = tqdm(dataloader, leave=False)
    for batch_idx, (x, y) in enumerate(loop):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pred = logits.argmax(dim=1)
        total += y.size(0)
        correct += (pred == y).sum().item()

        avg_loss = running_loss / (batch_idx + 1)
        acc = 100.0 * correct / total
        loop.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.2f}%")

    return running_loss / max(1, len(dataloader)), 100.0 * correct / total


def main():
    cfg = TrainConfig()
    seed_everything(cfg.seed)

    device = get_device()
    os.makedirs(cfg.ckpt_dir, exist_ok=True)

    # Data
    trainloader, testloader = get_dataloaders(
        batch_size=cfg.batch_size,
        data_dir=cfg.data_dir,
        num_workers=cfg.num_workers,
    )

    # Model
    model = get_resnet18_cifar(num_classes=10).to(device)

    # Optimizer/Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.t_max)

    # Resume (auto or manual)
    start_epoch = 0
    best_acc = 0.0

    resume_path = cfg.resume_path or find_auto_resume_path(cfg)
    if resume_path is not None and os.path.isfile(resume_path):
        ckpt = load_checkpoint(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_acc = float(ckpt.get("best_acc", 0.0))
        print(f"[RESUME] Loaded checkpoint: {resume_path}")
        print(f"[RESUME] start_epoch={start_epoch}, best_acc={best_acc:.2f}%")

    # Info
    print("=" * 70)
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint dir: {cfg.ckpt_dir}")
    print(f"Epochs: {cfg.epochs} | Batch size: {cfg.batch_size} | num_workers: {cfg.num_workers}")
    print("=" * 70)

    # Training loop
    for epoch in range(start_epoch, cfg.epochs):
        train_loss, train_acc = train_one_epoch(
            model, trainloader, optimizer, criterion, device
        )
        test_acc = evaluate(model, testloader, device)

        scheduler.step()

        if (epoch + 1) % cfg.print_every == 0:
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch+1:03d}/{cfg.epochs} | "
                f"loss={train_loss:.4f} | "
                f"train_acc={train_acc:.2f}% | "
                f"test_acc={test_acc:.2f}% | "
                f"lr={lr_now:.6f}"
            )

        # Save last checkpoint (always)
        last_path = os.path.join(cfg.ckpt_dir, cfg.last_name)
        save_checkpoint(last_path, {
            "epoch": epoch + 1,
            "best_acc": best_acc,
            "config": asdict(cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        })

        # Save best checkpoint
        if test_acc > best_acc:
            best_acc = test_acc
            best_path = os.path.join(cfg.ckpt_dir, cfg.best_name)
            save_checkpoint(best_path, {
                "epoch": epoch + 1,
                "best_acc": best_acc,
                "config": asdict(cfg),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            })
            print(f"[BEST] Saved new best: {best_acc:.2f}% -> {best_path}")

    print("=" * 70)
    print(f"Training finished. Best baseline accuracy: {best_acc:.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    # لازم برای Windows + DataLoader multiprocessing (حتی اگر num_workers=0 هم مشکلی ندارد)
    main()
