import argparse
import glob
import numpy as np
import matplotlib.pyplot as plt
import torch

import io
import pyarrow.parquet as pq
from PIL import Image

from utils.dataset import get_dataloaders
from train import get_device
from models.unet import UNet
from models.segformer import SegFormerB0
from models.spiking_unet import SpikingUNet

PALETTE = {
    0: [160, 110, 70],   # Soil (brown)
    1: [90, 120, 170],   # Bedrock (blue-gray)
    2: [235, 200, 80],   # Sand (gold)
    3: [220, 50, 50],    # Big Rock (red)
}


def make_overlay(gray_img, mask):
    """Blend grayscale (H, W) uint8 image with colorized mask (H, W), leaving 255 untouched."""
    rgb = np.stack([gray_img, gray_img, gray_img], axis=-1).astype(np.float32)  # (H, W, 3)
    color = np.zeros_like(rgb)
    for cls, col in PALETTE.items():
        color[mask == cls] = col
    valid = mask != 255
    out = rgb.copy()
    out[valid] = 0.55 * rgb[valid] + 0.45 * color[valid]
    return out.astype(np.uint8)

def pick_samples(test_ds, k=4):
    """Scan test_min3 and return top-k indices with Big-Rock + high class density."""
    scored = []
    for idx in range(len(test_ds)):
        _, mask = test_ds[idx]
        valid = mask[mask != 255]
        if valid.numel() == 0:
            continue
        n_classes = len(torch.unique(valid))
        big_rock_px = int((mask == 3).sum().item())
        labeled_frac = (mask != 255).float().mean().item()
        scored.append(((n_classes, big_rock_px > 100, labeled_frac, big_rock_px), idx))

    scored.sort(reverse=True)
    return [idx for _, idx in scored[:k]]


def load_inv(parquet_path, indices, img_size=512):
    """Return list of boolean (H, W) masks where rover_mask == 1 or range_mask == 1."""
    table = pq.read_table(parquet_path, columns=["rover_mask", "range_mask", "has_labels"])
    table = table.filter(table["has_labels"])
    invalid_list = []
    for idx in indices:
        inv = np.zeros((img_size, img_size), dtype=bool)
        for col in ("rover_mask", "range_mask"):
            cell = table[col][idx].as_py()
            if cell is not None:
                m = Image.open(io.BytesIO(cell["bytes"])).resize((img_size, img_size), Image.Resampling.NEAREST)
                inv |= (np.array(m) > 0)
        invalid_list.append(inv)

    return invalid_list


def navcam_gt_model(image, mask, preds, model, invalids):
    """Compares the original image, ground truth and a specified model in 3 subplots."""
    fig, axes = plt.subplots(len(image), 3, figsize=(12, 4 * len(image)))
    for i in range(len(image)):
        gray = (image[i, 0].numpy() * 255).astype(np.uint8)
        gt = mask[i].numpy()
        pred = preds[i]
        pred = np.where(invalids[i], 255, pred)

        axes[i, 0].imshow(gray, cmap="gray")
        axes[i, 0].set_title("Navcam Input")
        axes[i, 1].imshow(make_overlay(gray, gt))
        axes[i, 1].set_title("Ground Truth (255=uncolored)")
        axes[i, 2].imshow(make_overlay(gray, pred))
        axes[i, 2].set_title(f"{model} Prediction")
        for j in range(3):
            axes[i, j].axis("off")

    return fig, axes

def models(image, mask, preds_unet, preds_segformer, preds_spiking, invalids):
    """Compares the ground truth with every model in 4 subplots."""
    fig, axes = plt.subplots(len(image), 4, figsize=(12, 4 * len(image)))
    for i in range(len(image)):
        gray = (image[i, 0].numpy() * 255).astype(np.uint8)
        gt = mask[i].numpy()

        pred_unet = preds_unet[i]
        pred_segformer = preds_segformer[i]
        pred_spiking = preds_spiking[i]

        # masking images with 255 where pixel is rover hardware or >30m sky (make overlay hides 255 anyway)
        pred_unet = np.where(invalids[i], 255, pred_unet)
        pred_segformer = np.where(invalids[i], 255, pred_segformer)
        pred_spiking = np.where(invalids[i], 255, pred_spiking)

        axes[i, 0].imshow(make_overlay(gray, gt))
        axes[i, 0].set_title("GT")

        axes[i, 1].imshow(make_overlay(gray, pred_unet))
        axes[i, 1].set_title("UNet")

        axes[i, 2].imshow(make_overlay(gray, pred_segformer))
        axes[i, 2].set_title("Segformer")

        axes[i, 3].imshow(make_overlay(gray, pred_spiking))
        axes[i, 3].set_title("Spiking-UNet")
        for j in range(4):
            axes[i, j].axis("off")

    return fig, axes


def main():
    device = get_device()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unet")
    parser.add_argument("--T", type=int, default=4)
    parser.add_argument("--mode", type=str, default="navcam_gt_model")
    args = parser.parse_args()

    train_paths = sorted(glob.glob("data/raw/train-*.parquet"))
    test_paths = sorted(glob.glob("data/raw/test_min3-*.parquet"))
    train_loader, val_loader, test_loader = get_dataloaders(
        train_paths, test_paths, batch_size=4
    )

    unet = UNet(in_channels=1, num_classes=4, base=16).to(device)
    segformer = SegFormerB0(num_classes=4).to(device)
    spiking_unet = SpikingUNet(in_channels=1, num_classes=4, base=16, T=args.T).to(device)

    if args.model == "unet":
        model = unet
        model.load_state_dict(torch.load("checkpoints/e01_best_unet.pt", map_location=device, weights_only=True))
        save_path = f"data/preview/infer_{args.model}.png"
    elif args.model == "segformer":
        model = segformer
        model.load_state_dict(torch.load("checkpoints/best_segformer.pt", map_location=device, weights_only=True))
        save_path = f"data/preview/infer_{args.model}.png"
    else:
        model = spiking_unet
        model.load_state_dict(torch.load(f"checkpoints/snn/best_spiking-unet_T{args.T}.pt", map_location=device, weights_only=True))
        save_path = f"data/preview/infer_{args.model}_T{args.T}.png"

    if args.mode == "models":
        save_path = "data/preview/infer_models.png"
        unet.load_state_dict(torch.load("checkpoints/e01_best_unet.pt", map_location=device, weights_only=True))
        segformer.load_state_dict(torch.load("checkpoints/best_segformer.pt", map_location=device, weights_only=True))
        spiking_unet.load_state_dict(torch.load(f"checkpoints/snn/best_spiking-unet_T{args.T}.pt", map_location=device, weights_only=True))

        unet.eval()
        segformer.eval()
        spiking_unet.eval()
    else:
        model.eval()

    indices = pick_samples(test_loader.dataset, k = 4)
    image = torch.stack([test_loader.dataset[i][0] for i in indices])
    mask = torch.stack([test_loader.dataset[i][1] for i in indices])
    invalids = load_inv(test_paths[0], indices)

    with torch.no_grad():
        if args.mode == "navcam_gt_model":
            logits = model(image.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()

            fig, axes = navcam_gt_model(image, mask, preds, args.model, invalids)
        else:
            logits_unet = unet(image.to(device))
            logits_segformer = segformer(image.to(device))
            logits_spiking = spiking_unet(image.to(device))

            preds_unet = logits_unet.argmax(dim=1).cpu().numpy()
            preds_segformer = logits_segformer.argmax(dim=1).cpu().numpy()
            preds_spiking = logits_spiking.argmax(dim=1).cpu().numpy()

            fig, axes = models(image, mask, preds_unet, preds_segformer, preds_spiking, invalids)


    plt.tight_layout()

    plt.savefig(save_path, dpi=150)
    print(f"Saved {save_path}.")


if __name__ == "__main__":
    main()