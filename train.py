import argparse
import glob
import torch
import torch.nn as nn

from dataset import get_dataloaders
from metrics import SegmentationMetrics
from unet import UNet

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()

    device = get_device()
    train_paths = sorted(glob.glob("data/raw/train-*.parquet"))
    test_paths = sorted(glob.glob("data/raw/test_min3-*.parquet"))
    train_loader, val_loader, test_loader = get_dataloaders(
        train_paths, test_paths, batch_size=args.batch_size
    )

    model = UNet(in_channels=1, num_classes=4, base=16).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = SegmentationMetrics()

    if args.overfit_one_batch:
        overfit_one_batch(model, train_loader, criterion, optimizer, metrics, device, steps=args.steps)
    else:
        pass

if __name__ == "__main__":
    main()