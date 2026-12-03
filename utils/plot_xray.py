import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from train import get_device
from utils.dataset import AI4MarsDataset
from infer import pick_samples, load_inv, make_overlay
from models.unet import UNet
from models.spiking_unet import SpikingUNet

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "figure.facecolor": "white",
})


def capture_snn_traces(model, x):
    """Run SpikingUNet forward while recording enc1.lif2 (spk, mem) and head logits at every timestep."""
    spks, mems, step_logits = [], [], []

    def lif_hook(mod, inp, out):
        spks.append(out[0].detach().cpu())
        mems.append(out[1].detach().cpu())

    def head_hook(mod, inp, out):
        step_logits.append(out.detach().cpu())

    h_lif = model.enc1.lif2.register_forward_hook(lif_hook)
    h_head = model.head.register_forward_hook(head_hook)
    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        h_lif.remove()
        h_head.remove()

    return spks, mems, step_logits


def capture_unet_enc1(model, x):
    """Capture U-Net enc1 ReLU output (1, 16, 512, 512) for 32-bit comparison."""
    feats = []
    h = model.enc1.register_forward_hook(lambda mod, inp, out: feats.append(out.detach().cpu()))
    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        h.remove()
    return feats[0]


def pick_best_channel(spk_list):
    """Pick an enc1 channel with clear spatial structure and healthy 15-40% firing rate."""
    avg = torch.stack(spk_list, dim=0).mean(dim=0)[0]  # (16, H, W)
    best_c, best_score = 0, -1.0
    for c in range(avg.shape[0]):
        f = avg[c]
        r = f.mean().item()
        std = f.std().item()
        # Prefer channels that are neither dead nor saturated, with high edge variance
        if 0.08 <= r <= 0.45 and std > best_score:
            best_score = std
            best_c = c
    return best_c


def main():
    device = get_device()
    test_path = "data/raw/test_min3-00000-of-00001.parquet"
    test_ds = AI4MarsDataset([test_path])

    # Pick the 2nd richest sample (the dramatic Big Rock + Sand + Bedrock frame!)
    indices = pick_samples(test_ds, k=4)
    sample_idx = indices[1]
    img_t, mask_t = test_ds[sample_idx]
    inv = load_inv(test_path, [sample_idx])[0]

    x = img_t.unsqueeze(0).to(device)  # (1, 1, 512, 512)
    gray = (img_t[0].numpy() * 255).astype(np.uint8)
    gt = mask_t.numpy()

    # Load models
    snn_t4 = SpikingUNet(1, 4, 16, T=4).to(device)
    snn_t4.load_state_dict(torch.load("checkpoints/snn/best_spiking-unet_T4.pt", map_location=device, weights_only=True))
    snn_t4.eval()

    snn_t1 = SpikingUNet(1, 4, 16, T=1, norm="bn").to(device)
    snn_t1.load_state_dict(torch.load("checkpoints/snn/best_spiking-unet_T1.pt", map_location=device, weights_only=True))
    snn_t1.eval()

    unet = UNet(1, 4, 16).to(device)
    unet.load_state_dict(torch.load("checkpoints/e01_best_unet.pt", map_location=device, weights_only=True))
    unet.eval()

    spks4, mems4, logits4 = capture_snn_traces(snn_t4, x)
    spks1, _, _ = capture_snn_traces(snn_t1, x)
    unet_enc1 = capture_unet_enc1(unet, x)[0]  # (16, 512, 512)

    c4 = pick_best_channel(spks4)
    c1 = pick_best_channel(spks1)
    # Pick highest-contrast U-Net enc1 channel for fair 32-bit comparison
    cu = int(torch.argmax(unet_enc1.view(16, -1).std(dim=1)).item())

    fig, axes = plt.subplots(3, 5, figsize=(15.5, 9.6), dpi=250)
    fig.suptitle(
        "SpikeNav X-Ray: Inside Spiking U-Net (T=4) on an AI4Mars Big Rock Hazard Frame",
        fontsize=13.5, fontweight="bold", color="#1E3A5F", y=0.985
    )

    # ---------------------------------------------------------
    # Row 1: Sparsity — Binary Spikes S[t] across t = 1..4
    # ---------------------------------------------------------
    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("Navcam Input (512×512)", fontsize=9.5, fontweight="bold", color="#1E3A5F")
    for t in range(4):
        s_map = spks4[t][0, c4].numpy()
        r_pct = s_map.mean() * 100.0
        axes[0, t + 1].imshow(s_map, cmap="inferno", vmin=0, vmax=1)
        axes[0, t + 1].set_title(f"enc1 Spike S[t={t+1}] ({r_pct:.1f}% active)", fontsize=9.2, fontweight="bold", color="#B84A27")

    # ---------------------------------------------------------
    # Row 2: Membrane Potential V[t] & Bit-Precision Progression
    # ---------------------------------------------------------
    v1 = mems4[0][0, c4].numpy()
    v4 = mems4[3][0, c4].numpy()
    vmax_v = max(np.percentile(v4, 99), 1.0)
    axes[1, 0].imshow(v1, cmap="viridis", vmin=0, vmax=vmax_v)
    axes[1, 0].set_title("Membrane V[t=1] (cold start)", fontsize=9.2, fontweight="bold", color="#1E3A5F")

    axes[1, 1].imshow(v4, cmap="viridis", vmin=0, vmax=vmax_v)
    axes[1, 1].set_title("Membrane V[t=4] (charged)", fontsize=9.2, fontweight="bold", color="#1E3A5F")

    axes[1, 2].imshow(spks1[0][0, c1].numpy(), cmap="magma", vmin=0, vmax=1)
    axes[1, 2].set_title("SNN T=1 (1-bit: 2 levels)", fontsize=9.2, fontweight="bold", color="#B84A27")

    avg_s4 = torch.stack(spks4, dim=0).mean(dim=0)[0, c4].numpy()
    axes[1, 3].imshow(avg_s4, cmap="magma", vmin=0, vmax=1)
    axes[1, 3].set_title("SNN T=4 avg S (5 levels)", fontsize=9.2, fontweight="bold", color="#B84A27")

    u_map = unet_enc1[cu].numpy()
    axes[1, 4].imshow(u_map, cmap="magma", vmin=0, vmax=np.percentile(u_map, 99))
    axes[1, 4].set_title("U-Net ReLU (32-bit float)", fontsize=9.2, fontweight="bold", color="#10B981")

    # ---------------------------------------------------------
    # Row 3: Multi-Step Prediction Sharpening (t=1 -> t=1..4)
    # ---------------------------------------------------------
    axes[2, 0].imshow(make_overlay(gray, gt))
    axes[2, 0].set_title("Ground Truth (min3)", fontsize=9.5, fontweight="bold", color="#1E3A5F")

    for t in range(4):
        cum_logits = torch.stack(logits4[: t + 1], dim=0).mean(dim=0)  # (1, 4, 512, 512)
        pred = cum_logits.argmax(dim=1)[0].numpy()
        pred = np.where(inv, 255, pred)
        axes[2, t + 1].imshow(make_overlay(gray, pred))
        lbl = "Pred (t=1 only)" if t == 0 else f"Pred avg (t=1..{t+1})"
        axes[2, t + 1].set_title(lbl, fontsize=9.2, fontweight="bold", color="#1E3A5F")

    for r in range(3):
        for c in range(5):
            axes[r, c].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs("data/preview", exist_ok=True)
    out_path = "data/preview/snn_xray.png"
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} (sample_idx={sample_idx}, ch_t4={c4}, ch_t1={c1}, ch_unet={cu})")


if __name__ == "__main__":
    main()
