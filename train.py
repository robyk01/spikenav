import argparse
import glob
import json
import sys
import numpy as np
import torch
import torch.nn as nn
import os
import snntorch as snn

from utils.dataset import get_dataloaders
from utils.metrics import SegmentationMetrics
from models.unet import UNet
from models.segformer import SegFormerB0
from models.convnextv2 import ConvNextV2
from models.spiking_unet import SpikingUNet
from models.spiking_resenc_unet import SpikingResEncUNet
from models.resenc_unet import ResEncUNet
from utils.loss import CombinedLoss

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
    total_loss = 0.0
    use_cuda = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16 # optimization for L4/T4 gpus
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))
    is_snn = isinstance(model, (SpikingUNet, SpikingResEncUNet)) or isinstance(model, SpikingResEncUNet)

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            logits = model(images)
            loss = criterion(logits, masks)
        if is_snn:
            for mod in model.modules():
                if isinstance(mod, snn.Leaky):
                    mod.reset = None
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        del logits, loss

    return total_loss / len(loader), {"mIoU": None}

def evaluate(model, loader, criterion, metrics, device):
    model.eval()
    metrics.reset()
    total_loss = 0.0
    use_cuda = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16

    firing_rates = []
    hooks = [
        m.register_forward_hook(lambda mod, inp, out: firing_rates.append(out[0].detach().mean()))
        for m in model.modules()
        if isinstance(m, snn.Leaky)
    ]

    try:
        with torch.no_grad():
            for images, masks in loader:
                images, masks = images.to(device), masks.to(device)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    logits = model(images)
                    loss = criterion(logits, masks)

                total_loss += loss.item()
                metrics.update(logits, masks)
    finally:
        for h in hooks:
            h.remove()

    stats = metrics.compute()
    stats["avg_firing_rate"] = (sum(firing_rates) / len(firing_rates)).mean().item() if firing_rates else None
    return total_loss / len(loader), stats

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--model", type=str, default="unet")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--T", type=int, default=4)
    parser.add_argument("--norm", type=str, default="gn")
    parser.add_argument("--full-sop", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = get_device()
    train_paths = sorted(glob.glob("data/raw/train-*.parquet"))
    test_paths = sorted(glob.glob("data/raw/test_min3-*.parquet"))
    train_loader, val_loader, test_loader = get_dataloaders(
        train_paths, test_paths, batch_size=args.batch_size, img_size=args.img_size, num_workers=args.num_workers
    )

    if args.model == "segformer":
        model = SegFormerB0(num_classes=4).to(device)
    elif args.model == "convnextv2":
        model = ConvNextV2(num_classes=4, embed_dim=256).to(device)
    elif args.model == "unet":
        model = UNet(in_channels=1, num_classes=4, base=16).to(device)
    elif args.model == "spiking-unet" or args.model == "spiking_unet":
        model = SpikingUNet(in_channels=1, num_classes=4, base=16, T=args.T, norm=args.norm, full_sop=args.full_sop).to(device)
    elif args.model in ("spiking_resenc_unet", "spiking-resenc-unet"):
        model = SpikingResEncUNet(in_channels=1, num_classes=4, base=16, T=args.T, norm=args.norm).to(device)
    elif args.model in ("resenc_unet", "resenc-unet"):
        model = ResEncUNet(in_channels=1, num_classes=4, base=16, norm=args.norm).to(device)
    else:
        raise ValueError(f"Model not found: {args.model}")

    print(f"Model loaded: {model}")
    

    criterion = CombinedLoss(ce_weight=0.5, sd_weight=0.5, ignore_index=255)
    print(f"Criterion init: {criterion}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"Optimizer init: {optimizer}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    metrics = SegmentationMetrics()
    print(f"Metrics init: {metrics}")

    SNN_MODELS = ("spiking_unet", "spiking-unet", "spiking_resenc_unet", "spiking-resenc-unet")
    os.makedirs(args.save_dir, exist_ok=True)
    if args.model in SNN_MODELS:
        fullsop = "fullsop" if args.full_sop else ""
        ckpt_path = os.path.join(args.save_dir, f"best_{args.model}_{args.img_size}_T{args.T}_{args.norm}_{fullsop}.pt")
    else:
        ckpt_path = os.path.join(args.save_dir, f"best_{args.model}_{args.img_size}.pt")
    ckpt_base = os.path.splitext(ckpt_path)[0]
    last_ckpt_path = ckpt_base + "_last.pt"
    history_path = ckpt_base + "_history.json"
    probe_path = ckpt_base + "_probe.npz"

    if args.overfit_one_batch:
        overfit_one_batch(model, train_loader, criterion, optimizer, metrics, device, steps=args.steps)
    else:
        # Pick 4 deterministic test frames (prioritizing Big Rock presence) to track learning per epoch
        probe_scored = []
        test_ds = test_loader.dataset
        for idx in range(len(test_ds)):
            _, m = test_ds[idx]
            br = int((m == 3).sum().item())
            n_cls = int((m != 255).any().item())
            probe_scored.append(((br > 50, br, n_cls), idx))
        probe_scored.sort(reverse=True)
        probe_indices = [idx for _, idx in probe_scored[:4]]
        probe_imgs = torch.stack([test_ds[i][0] for i in probe_indices]).to(device)
        probe_masks = torch.stack([test_ds[i][1] for i in probe_indices]).cpu().numpy().astype(np.uint8)
        probe_preds_epochs = []

        history = {
            "config": {
                "model": args.model,
                "img_size": args.img_size,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "T": args.T if args.model in SNN_MODELS else None,
                "norm": args.norm if args.model in SNN_MODELS else None,
                "full_sop": (True if "resenc" in args.model else args.full_sop) if args.model in SNN_MODELS else None,
            },
            "probe_indices": probe_indices,
            "epochs": [],
            "test": None,
        }

        best_score = -1.0
        start_epoch = 1

        if args.resume:
            if os.path.exists(last_ckpt_path):
                state = torch.load(last_ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                best_score = float(state.get("best_score", -1.0))
                start_epoch = int(state["epoch"]) + 1
                if os.path.exists(history_path):
                    with open(history_path) as f:
                        saved_hist = json.load(f)
                    history["epochs"] = saved_hist.get("epochs", [])[: state["epoch"]]
                if os.path.exists(probe_path):
                    probe_npz = np.load(probe_path)
                    probe_preds_epochs = list(probe_npz["preds"][: state["epoch"]])
                print(f"[Resume] Loaded {last_ckpt_path} (epoch {state['epoch']}, best Val mIoU {best_score*100:.2f}%). Continuing from epoch {start_epoch}.")
            elif os.path.exists(ckpt_path) and os.path.exists(history_path):
                with open(history_path) as f:
                    saved_hist = json.load(f)
                eps = saved_hist.get("epochs", [])
                if eps:
                    best_ep = max(eps, key=lambda e: e["val_mIoU"])
                    best_score = float(best_ep["val_mIoU"])
                    resumed_ep = int(best_ep["epoch"])
                    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
                    for _ in range(resumed_ep):
                        scheduler.step()
                    history["epochs"] = eps[:resumed_ep]
                    if os.path.exists(probe_path):
                        probe_npz = np.load(probe_path)
                        probe_preds_epochs = list(probe_npz["preds"][:resumed_ep])
                    start_epoch = resumed_ep + 1
                    print(f"[Resume] Loaded best weights from {ckpt_path} (best epoch {resumed_ep}, Val mIoU {best_score*100:.2f}%). Continuing from epoch {start_epoch}.")
            else:
                print(f"[Resume] No existing checkpoint found at {last_ckpt_path}; starting from epoch 1.")

        print("Training started.")
        for epoch in range(start_epoch, args.epochs + 1):
            train_loss, train_stats = train_one_epoch(
                model, train_loader, criterion, optimizer, metrics, device
            )
            val_loss, val_stats = evaluate(
                model, val_loader, criterion, metrics, device
            )
            current_lr = optimizer.param_groups[0]["lr"]
            fr_str = f" | Avg Firing Rate {val_stats['avg_firing_rate']*100:.2f}%" if val_stats["avg_firing_rate"] is not None else ""
            print(
                f"Epoch {epoch:2d}/{args.epochs} | LR {current_lr:.2e} | "
                f"Train Loss {train_loss:.4f} | Val mIoU {val_stats['mIoU']*100:.2f}% | Hazard Miss Rate {val_stats['hazard_miss_rate']*100:.2f}{fr_str}"
            )
            scheduler.step()

            history["epochs"].append({
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_mIoU": train_stats["mIoU"],
                "val_loss": val_loss,
                "val_mIoU": val_stats["mIoU"],
                "val_per_class_iou": val_stats["per-class_iou"],
                "val_hazard_miss_rate": val_stats["hazard_miss_rate"],
                "val_avg_firing_rate": val_stats["avg_firing_rate"],
            })
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)

            model.eval()
            with torch.no_grad():
                p_preds = model(probe_imgs).argmax(dim=1).cpu().numpy().astype(np.uint8)
            probe_preds_epochs.append(p_preds)
            np.savez_compressed(
                probe_path,
                indices=np.array(probe_indices, dtype=np.int32),
                images=(probe_imgs[:, 0].cpu().numpy() * 255).astype(np.uint8),
                masks=probe_masks,
                preds=np.stack(probe_preds_epochs, axis=0),
            )

            if val_stats["mIoU"] > best_score:
                best_score = val_stats["mIoU"]
                torch.save(model.state_dict(), ckpt_path)

            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_score": best_score,
                },
                last_ckpt_path,
            )


        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        test_loss, test_stats = evaluate(model, test_loader, criterion, metrics, device)
        fr_str = f" | Avg Firing Rate {test_stats['avg_firing_rate']*100:.2f}%" if test_stats["avg_firing_rate"] is not None else ""
        print(f"Test Loss {test_loss:.4f} | Test mIoU {test_stats['mIoU']*100:.2f}% | Per-class: {test_stats['per-class_iou']} | Test Hazard Miss Rate {test_stats['hazard_miss_rate']*100:.2f}%{fr_str}")

        history["test"] = {
            "test_loss": test_loss,
            "test_mIoU": test_stats["mIoU"],
            "test_per_class_iou": test_stats["per-class_iou"],
            "test_hazard_miss_rate": test_stats["hazard_miss_rate"],
            "test_avg_firing_rate": test_stats["avg_firing_rate"],
        }
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

if __name__ == "__main__":
    main()