import argparse
import glob
import numpy as np
import matplotlib.pyplot as plt
import torch

import os
import io
import pyarrow.parquet as pq
from PIL import Image
from matplotlib.patches import Patch

from utils.dataset import get_dataloaders
from train import get_device
from models.unet import UNet
from models.resenc_unet import ResEncUNet
from models.segformer import SegFormerB0
from models.convnextv2 import ConvNextV2
from models.spiking_unet import SpikingUNet
from models.spiking_resenc_unet import SpikingResEncUNet

CLASS_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]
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

def models_grid(image, mask, preds_dict, invalids):
    """Compare NavCam Input, Ground Truth, and all benchmark models in a tight grid."""
    col_names = ["NavCam Input", "Ground Truth"] + list(preds_dict.keys())
    n_rows = len(image)
    n_cols = len(col_names)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.05 * n_cols, 2.08 * n_rows + 0.45),
        gridspec_kw={"wspace": 0.03, "hspace": 0.04},
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n_rows):
        gray = (image[i, 0].numpy() * 255).astype(np.uint8)
        gt = mask[i].numpy()

        axes[i, 0].imshow(gray, cmap="gray")
        axes[i, 1].imshow(make_overlay(gray, gt))
        for col_idx, (mname, mpreds) in enumerate(preds_dict.items(), start=2):
            pred = np.where(invalids[i], 255, mpreds[i])
            axes[i, col_idx].imshow(make_overlay(gray, pred))

        for j in range(n_cols):
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(col_names[j], fontsize=9.5, fontweight="bold", pad=5)

    handles = [
        Patch(facecolor=np.array(PALETTE[c]) / 255.0, edgecolor="#333333", linewidth=0.5, label=CLASS_NAMES[c])
        for c in range(4)
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False,
        fontsize=9, bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.06, wspace=0.03, hspace=0.04)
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

    indices = pick_samples(test_loader.dataset, k=4)
    image = torch.stack([test_loader.dataset[i][0] for i in indices])
    mask = torch.stack([test_loader.dataset[i][1] for i in indices])
    invalids = load_inv(test_paths[0], indices)

    os.makedirs("data/preview", exist_ok=True)

    with torch.no_grad():
        if args.mode == "navcam_gt_model":
            if args.model == "unet":
                model = UNet(in_channels=1, num_classes=4, base=16).to(device)
                ckpt = "checkpoints/cnn/e01_best_unet.pt"
                save_path = f"data/preview/infer_{args.model}.png"
            elif args.model == "resenc_unet":
                model = ResEncUNet(in_channels=1, num_classes=4, base=16, norm="gn").to(device)
                ckpt = "checkpoints/cnn/resenc/best_resenc_unet_512.pt"
                save_path = f"data/preview/infer_{args.model}.png"
            elif args.model == "segformer":
                model = SegFormerB0(num_classes=4).to(device)
                ckpt = "checkpoints/vit/best_segformer.pt"
                save_path = f"data/preview/infer_{args.model}.png"
            elif args.model == "convnextv2":
                model = ConvNextV2(num_classes=4, embed_dim=256).to(device)
                ckpt = "checkpoints/vit/convnext/best_convnextv2_512.pt"
                save_path = f"data/preview/infer_{args.model}.png"
            elif args.model == "spiking_resenc_unet":
                model = SpikingResEncUNet(in_channels=1, num_classes=4, base=16, T=args.T, norm="gn").to(device)
                ckpt = f"checkpoints/snn/res enc/best_spiking_resenc_unet_512_T{args.T}_gn_.pt"
                save_path = f"data/preview/infer_{args.model}_T{args.T}.png"
            else:
                model = SpikingUNet(in_channels=1, num_classes=4, base=16, T=args.T).to(device)
                ckpt = f"checkpoints/snn/T{args.T}/best_spiking-unet_T{args.T}_512.pt"
                save_path = f"data/preview/infer_{args.model}_T{args.T}.png"

            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            model.eval()
            preds = model(image.to(device)).argmax(dim=1).cpu().numpy()
            fig, axes = navcam_gt_model(image, mask, preds, args.model, invalids)
            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
        else:
            specs = [
                ("U-Net\n(55.5 mJ)",          UNet(1, 4, 16),                             "checkpoints/cnn/e01_best_unet.pt"),
                ("ResEncU-Net\n(70.4 mJ)",    ResEncUNet(1, 4, 16, norm="gn"),            "checkpoints/cnn/resenc/best_resenc_unet_512.pt"),
                ("ConvNeXtV2*\n(34.4 mJ)",    ConvNextV2(4, embed_dim=256),               "checkpoints/vit/convnext/best_convnextv2_512.pt"),
                ("SegFormer-B0*\n(35.8 mJ)",  SegFormerB0(4),                             "checkpoints/vit/best_segformer.pt"),
                ("SpikingResEnc\n(11.6 mJ)",  SpikingResEncUNet(1, 4, 16, T=4, norm="gn"),"checkpoints/snn/res enc/best_spiking_resenc_unet_512_T4_gn_.pt"),
            ]
            preds_dict = {}
            x_dev = image.to(device)
            for label, m, ckpt in specs:
                m = m.to(device)
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                m.eval()
                preds_dict[label] = m(x_dev).argmax(dim=1).cpu().numpy()
                del m

            fig, axes = models_grid(image, mask, preds_dict, invalids)
            save_path = "data/preview/infer_models.png"
            fig.savefig(save_path, dpi=220, bbox_inches="tight", pad_inches=0.05)
            if os.path.isdir("paper/figures"):
                fig.savefig("paper/figures/infer_models.png", dpi=220, bbox_inches="tight", pad_inches=0.05)

    plt.close(fig)
    print(f"Saved {save_path}.")


if __name__ == "__main__":
    main()