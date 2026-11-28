import argparse
import glob
import torch
import torch.nn as nn

from dataset import get_dataloaders
from metrics import SegmentationMetrics
from unet import UNet
from loss import CombinedLoss

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def overfit_one_batch(model, loader, criterion, optimizer, metrics, device, steps=100):
    model.train()
    images, masks = next(iter(loader)) # grabs one batch
    images, masks = images.to(device), masks.to(device)

    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            metrics.reset()
            metrics.update(logits, masks)
            stats = metrics.compute()
            print(
                f"Step {step:3d}/{steps} | loss: {loss.item():.4f} "
                f"| acc: {stats['pixel_acc']*100:.2f}% | mIoU: {stats['mIoU']*100:.2f}%"
            )

def train_one_epoch(model, loader, criterion, optimizer, metrics, device):
    model.train()
    metrics.reset()
    total_loss = 0.0

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        metrics.update(logits, masks)

    return total_loss / len(loader), metrics.compute()

def evaluate(model, loader, criterion, metrics, device):
    model.eval()
    metrics.reset()
    total_loss = 0.0

    with torch.no_grad():
        for images, masks in loader:
                images, masks = images.to(device), masks.to(device)
        
                logits = model(images)
                loss = criterion(logits, masks)
        
                total_loss += loss.item()
                metrics.update(logits, masks)
        
    return total_loss / len(loader), metrics.compute()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    device = get_device()
    train_paths = sorted(glob.glob("data/raw/train-*.parquet"))
    test_paths = sorted(glob.glob("data/raw/test_min3-*.parquet"))
    train_loader, val_loader, test_loader = get_dataloaders(
        train_paths, test_paths, batch_size=args.batch_size
    )

    model = UNet(in_channels=1, num_classes=4, base=16).to(device)
    print(f"Model loaded: {model}")

    criterion = CombinedLoss(ce_weight=0.5, sd_weight=0.5, ignore_index=255)
    print(f"Criterion init: {criterion}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print(f"Optimizer init: {optimizer}")

    metrics = SegmentationMetrics()
    print(f"Metrics init: {metrics}")

    if args.overfit_one_batch:
        overfit_one_batch(model, train_loader, criterion, optimizer, metrics, device, steps=args.steps)
    else:
        best_score = -1.0
        print("Training started.")
        for epoch in range(1, args.epochs + 1):
            train_loss, train_stats = train_one_epoch(
                model, train_loader, criterion, optimizer, metrics, device
            )
            val_loss, val_stats = evaluate(
                model, val_loader, criterion, metrics, device
            )
            print(
                f"Epoch {epoch:2d}/{args.epochs} | "
                f"Train Loss {train_loss:.4f} | Val mIoU {val_stats['mIoU']*100:.2f}% | Hazard Miss Rate {val_stats['hazard_miss_rate']*100:.2f}"
            )

            if val_stats["mIoU"] > best_score:
                best_score = val_stats["mIoU"]
                torch.save(model.state_dict(), "best_unet.pt")

        model.load_state_dict(torch.load("best_unet.pt", map_location=device, weights_only=True))
        test_loss, test_stats = evaluate(model, test_loader, criterion, metrics, device)
        print(f"Test Loss {test_loss:.4f} | Test mIoU {test_stats['mIoU']*100:.2f}% | Per-class: {test_stats['per-class_iou']} | Test Hazard Miss Rate {test_stats['hazard_miss_rate']*100:.2f}%")

if __name__ == "__main__":
    main()