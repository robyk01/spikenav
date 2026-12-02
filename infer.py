import glob
import numpy as np
import matplotlib.pyplot as plt
import torch

from utils.dataset import get_dataloaders
from train import get_device
from models.unet import UNet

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


def main():
    device = get_device()

    train_paths = sorted(glob.glob("data/raw/train-*.parquet"))
    test_paths = sorted(glob.glob("data/raw/test_min3-*.parquet"))
    train_loader, val_loader, test_loader = get_dataloaders(
        train_paths, test_paths, batch_size=4
    )

    model = UNet(in_channels=1, num_classes=4, base=16).to(device)
    model.load_state_dict(torch.load("best_unet.pt", map_location=device, weights_only=True))
    model.eval()

    image, mask = next(iter(test_loader))

    with torch.no_grad():
        logits = model(image.to(device))
        preds = logits.argmax(dim=1).cpu().numpy()

        fig, axes = plt.subplots(len(image), 3, figsize=(12, 4 * len(image)))
        for i in range(len(image)):
            gray = (image[i, 0].numpy() * 255).astype(np.uint8)
            gt = mask[i].numpy()
            pred = preds[i]

            axes[i, 0].imshow(gray, cmap="gray")
            axes[i, 0].set_title("Navcam Input")
            axes[i, 1].imshow(make_overlay(gray, gt))
            axes[i, 1].set_title("Ground Truth (255=uncolored)")
            axes[i, 2].imshow(make_overlay(gray, pred))
            axes[i, 2].set_title("U-Net Prediction")
            for j in range(3):
                axes[i, j].axis("off")

    plt.tight_layout()
    plt.savefig("data/preview/infer_check.png", dpi=150)
    print("Saved data/preview/infer_check.png")


if __name__ == "__main__":
    main()