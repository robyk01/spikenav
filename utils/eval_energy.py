import torch
import torch.nn as nn

from train import get_device
from utils.dataset import AI4MarsDataset

from models.unet import UNet
from models.segformer import SegFormerB0
from models.spiking_unet import SpikingUNet
from models.spiking_resenc_unet import SpikingResEncUNet

SEGFORMER_ATTN_MACS = 2 * 2 * (128**2 * 256 * 32 + 64**2 * 256 * 64 + 32**2 * 256 * 160 + 16**2 * 256 * 256)

def measure_model(model, x, is_snn=False, full_sop=False):
    totals = {"macs": 0.0, "sops": 0.0}
    seen = set()

    def make_hook(name):
        def hook(mod, inp, out):
            x_in = inp[0]
            if isinstance(mod, nn.Conv2d):
                _, cout, hout, wout = out.shape
                kh, kw = mod.kernel_size
                layer_macs = cout * hout * wout * (mod.in_channels // mod.groups) * kh * kw

            elif isinstance(mod, nn.ConvTranspose2d):
                _, cin, hin, win = x_in.shape
                kh, kw = mod.kernel_size
                layer_macs = cin * hin * win * mod.out_channels * kh * kw

            elif isinstance(mod, nn.Linear):
                n_tokens = x_in.numel() // mod.in_features
                layer_macs = n_tokens * mod.in_features * mod.out_features

            if not is_snn:
                totals["macs"] += layer_macs
            elif name in ("enc1.conv1", "enc1.shortcut.0"):
                if name not in seen:
                    totals["macs"] += layer_macs
                seen.add(name)
            elif (not full_sop) and name.startswith("dec") and name.endswith(".conv1"):
                # First half of channels come from ConvTranspose2d (continuous floats -> MACs);
                # second half come from encoder skip connection (binary spikes -> SOPs).
                half = x_in.shape[1] // 2
                r_skip = (x_in[:, half:] != 0).float().mean().item()
                totals["macs"] += 0.5 * layer_macs
                totals["sops"] += 0.5 * r_skip * layer_macs
            else:
                r_in = (x_in != 0).float().mean().item()
                totals["sops"] += r_in * layer_macs

        return hook

    handles = [
        mod.register_forward_hook(make_hook(name))
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear))
    ]

    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        for h in handles:
            h.remove()

    return totals


def main():
    device = get_device()
    test_ds = AI4MarsDataset(["data/raw/test_min3-00000-of-00001.parquet"])
    samples = [test_ds[i][0].unsqueeze(0).to(device) for i in range(20)]

    # (name, model, checkpoint path, is_snn, full_sop)
    configs = [
        ("E01 UNet",        UNet(1, 4, 16),                      "checkpoints/e01_best_unet.pt",            False, False),
        ("E02 SegFormer",   SegFormerB0(4),                      "checkpoints/best_segformer.pt",           False, False),
        ("E03 SNN (T=1)",   SpikingUNet(1, 4, 16, T=1, norm="bn"), "checkpoints/snn/best_spiking-unet_T1.pt", True,  False),
        ("E04 SNN (T=2)",   SpikingUNet(1, 4, 16, T=2),          "checkpoints/snn/best_spiking-unet_T2.pt", True,  False),
        ("E05 SNN (T=4)",   SpikingUNet(1, 4, 16, T=4),          "checkpoints/snn/best_spiking-unet_T4.pt", True,  False),
        ("E06 SNN (T=8)",   SpikingUNet(1, 4, 16, T=8),          "checkpoints/snn/best_spiking-unet_T8.pt", True,  False),
    ]

    for label, model, ckpt, is_snn, full_sop in configs:
        model = model.to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.eval()

        if is_snn:
            runs = [measure_model(model, x, is_snn=True, full_sop=full_sop) for x in samples]
            macs = sum(r["macs"] for r in runs) / len(runs)
            sops = sum(r["sops"] for r in runs) / len(runs)
        else:
            res = measure_model(model, samples[0], is_snn=False)
            macs = res["macs"] + (SEGFORMER_ATTN_MACS if "SegFormer" in label else 0.0)
            sops = 0.0

        gmacs, gsops = macs / 1e9, sops / 1e9
        energy_mj = gmacs * 4.6 + gsops * 0.9
        print(f"{label:15s} | GMACs: {gmacs:6.3f} | GSOPs: {gsops:6.3f} | Energy: {energy_mj:6.2f} mJ")

if __name__ == "__main__":
    main()

