import base64
import io
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from models.segformer import SegFormerB0
from models.spiking_resenc_unet import SpikingResEncUNet
from models.spiking_unet import SpikingUNet
from models.unet import UNet
from train import get_device
from utils.dataset import AI4MarsDataset
from utils.loss import CombinedLoss

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_PARQUET = os.path.join(ROOT, "data", "raw", "test_min3-00000-of-00001.parquet")
CLASS_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]
PALETTE = {
    0: np.array([160, 110, 70], dtype=np.float32),
    1: np.array([90, 120, 170], dtype=np.float32),
    2: np.array([235, 200, 80], dtype=np.float32),
    3: np.array([220, 50, 50], dtype=np.float32),
}


def arr_to_b64_png(rgb_uint8):
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_overlay_rgb(gray_u8, mask):
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32)
    color = np.zeros_like(rgb)
    for cls_id, col in PALETTE.items():
        color[mask == cls_id] = col
    valid = mask != 255
    out = rgb.copy()
    out[valid] = 0.52 * rgb[valid] + 0.48 * color[valid]
    return out.astype(np.uint8)


def make_hazard_overlap_rgb(gray_u8, gt, pred):
    """
    Visualizes rover safety pixel outcomes:
    - Bright Red: Missed Hazard (FN_haz: GT in {2,3}, Pred in {0,1})
    - Green: Caught Hazard (TP_haz: GT in {2,3}, Pred in {2,3})
    - Amber: False Hazard Alarm (FP_haz: GT in {0,1}, Pred in {2,3})
    - Dim Gray: Correct Safe (GT in {0,1}, Pred in {0,1})
    - Original Grayscale: Ignore (255)
    """
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32)
    out = rgb * 0.45

    valid = gt != 255
    is_haz_gt = valid & ((gt == 2) | (gt == 3))
    is_safe_gt = valid & ((gt == 0) | (gt == 1))
    is_haz_pred = (pred == 2) | (pred == 3)
    is_safe_pred = (pred == 0) | (pred == 1)

    tp_haz = is_haz_gt & is_haz_pred
    fn_haz = is_haz_gt & is_safe_pred
    fp_haz = is_safe_gt & is_haz_pred
    tn_safe = is_safe_gt & is_safe_pred

    out[tn_safe] = 0.72 * rgb[tn_safe] + 0.28 * np.array([70, 120, 180], dtype=np.float32)
    out[tp_haz] = 0.35 * rgb[tp_haz] + 0.65 * np.array([34, 197, 94], dtype=np.float32)
    out[fp_haz] = 0.35 * rgb[fp_haz] + 0.65 * np.array([245, 158, 11], dtype=np.float32)
    out[fn_haz] = 0.20 * rgb[fn_haz] + 0.80 * np.array([239, 68, 68], dtype=np.float32)
    out[~valid] = rgb[~valid] * 0.30
    return out.astype(np.uint8)


def heat_to_rgb(arr_2d, colormap="viridis"):
    a = arr_2d.astype(np.float32)
    mn, mx = float(a.min()), float(a.max())
    if mx - mn > 1e-8:
        a = (a - mn) / (mx - mn)
    else:
        a = np.zeros_like(a)

    if colormap == "spike":
        r = (a * 250).astype(np.uint8)
        g = (a * 230).astype(np.uint8)
        b = (a * 90).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)

    if colormap == "signed":
        # Blue -> dark -> amber/red
        pos = np.clip(a * 2.0 - 1.0, 0.0, 1.0)
        neg = np.clip(1.0 - a * 2.0, 0.0, 1.0)
        r = (pos * 245 + 20).astype(np.uint8)
        g = ((1.0 - np.abs(a * 2.0 - 1.0)) * 70 + 20).astype(np.uint8)
        b = (neg * 245 + 20).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)

    # Viridis-like perceptual ramp
    r = np.clip(255 * (0.26 + 0.72 * a ** 1.6), 0, 255).astype(np.uint8)
    g = np.clip(255 * (0.05 + 0.88 * np.sin(a * np.pi * 0.65)), 0, 255).astype(np.uint8)
    b = np.clip(255 * (0.33 + 0.45 * np.sin(a * np.pi) - 0.2 * a), 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def tile_filters_rgb(weight_tensor, tile_px=40):
    """Render first-layer conv filters (Out, In, kH, kW) as a crisp grid."""
    w = weight_tensor.detach().cpu().numpy()
    if w.ndim != 4:
        return None
    if w.shape[1] >= 3:
        w = w[:, :3].mean(axis=1)
    else:
        w = w[:, 0]
    n = min(w.shape[0], 16)
    cols = 4 if n > 4 else n
    rows = int(np.ceil(n / cols))
    pad = 4
    canvas = np.full((rows * (tile_px + pad) + pad, cols * (tile_px + pad) + pad, 3), 22, dtype=np.uint8)
    mx = max(float(np.abs(w[:n]).max()), 1e-6)
    for i in range(n):
        normed = (w[i] / (2.0 * mx)) + 0.5
        rgb = heat_to_rgb(normed, colormap="signed")
        tile = np.array(Image.fromarray(rgb).resize((tile_px, tile_px), Image.Resampling.NEAREST))
        r_idx, c_idx = divmod(i, cols)
        y0 = pad + r_idx * (tile_px + pad)
        x0 = pad + c_idx * (tile_px + pad)
        canvas[y0 : y0 + tile_px, x0 : x0 + tile_px] = tile
    return canvas


class SpikeNavLensEngine:
    def __init__(self):
        self.device = get_device()
        self.criterion = CombinedLoss(ce_weight=0.5, sd_weight=0.5, ignore_index=255)
        self.datasets = {}
        self.models = {}
        self.loaded_cache = {}
        self.discover_checkpoints()

    def get_test_ds(self, img_size=512):
        if img_size not in self.datasets:
            self.datasets[img_size] = AI4MarsDataset([TEST_PARQUET], img_size=img_size)
        return self.datasets[img_size]

    def discover_checkpoints(self):
        self.models.clear()
        ckpt_root = os.path.join(ROOT, "checkpoints")
        if not os.path.exists(ckpt_root):
            return

        for dirpath, _, filenames in os.walk(ckpt_root):
            for fn in sorted(filenames):
                if not fn.endswith(".pt") or fn == "base_unet.pt" or fn.endswith("_last.pt"):
                    continue
                full_path = os.path.join(dirpath, fn)
                rel = os.path.relpath(full_path, ckpt_root)
                low = fn.lower()

                img_size = 256 if "_256" in low else 512
                if "segformer" in low:
                    arch = "segformer"
                    T = None
                    full_sop = False
                    norm = None
                elif "spiking" in low:
                    arch = "spiking_resenc_unet" if "resenc" in low else "spiking_unet"
                    m = re.search(r"_t(\d+)", low)
                    T = int(m.group(1)) if m else 4
                    full_sop = True if arch == "spiking_resenc_unet" else ("fullsop" in low)
                    sd = torch.load(full_path, map_location="cpu", weights_only=True)
                    norm = "bn" if any("running_mean" in k for k in sd.keys()) else "gn"
                else:
                    arch = "unet"
                    T = None
                    full_sop = False
                    norm = "bn"

                stem = os.path.splitext(full_path)[0]
                hist_path = stem + "_history.json"
                probe_path = stem + "_probe.npz"
                self.models[rel] = {
                    "id": rel,
                    "label": self._format_label(rel, arch, img_size, T, norm),
                    "path": full_path,
                    "arch": arch,
                    "img_size": img_size,
                    "T": T,
                    "full_sop": full_sop,
                    "norm": norm,
                    "has_history": os.path.exists(hist_path),
                    "history_path": hist_path,
                    "has_probe": os.path.exists(probe_path),
                    "probe_path": probe_path,
                }

    @staticmethod
    def _format_label(rel, arch, img_size, T, norm):
        if arch == "segformer":
            return f"SegFormer-B0 ({img_size}px) [{rel}]"
        if arch == "spiking_resenc_unet":
            return f"Spiking ResEnc U-Net T={T} {norm.upper()} ({img_size}px) [{rel}]"
        if arch == "spiking_unet":
            return f"Spiking U-Net T={T} {norm.upper()} ({img_size}px) [{rel}]"
        return f"U-Net ({img_size}px) [{rel}]"

    def load_model(self, model_id):
        if model_id in self.loaded_cache:
            return self.loaded_cache[model_id]
        info = self.models[model_id]
        if info["arch"] == "segformer":
            model = SegFormerB0(num_classes=4)
        elif info["arch"] == "spiking_resenc_unet":
            model = SpikingResEncUNet(in_channels=1, num_classes=4, base=16, T=info["T"], norm=info["norm"])
        elif info["arch"] == "spiking_unet":
            model = SpikingUNet(in_channels=1, num_classes=4, base=16, T=info["T"], norm=info["norm"], full_sop=info.get("full_sop", False))
        else:
            model = UNet(in_channels=1, num_classes=4, base=16)
        sd = torch.load(info["path"], map_location=self.device, weights_only=True)
        model.load_state_dict(sd)
        model.to(self.device).eval()
        self.loaded_cache[model_id] = model
        return model

    def list_samples(self, img_size=512, limit=24):
        ds = self.get_test_ds(img_size)
        scored = []
        for idx in range(len(ds)):
            _, mask = ds[idx]
            valid = mask[mask != 255]
            if valid.numel() == 0:
                continue
            br = int((mask == 3).sum().item())
            sand = int((mask == 2).sum().item())
            n_cls = len(torch.unique(valid))
            scored.append(((br > 50, n_cls, br, sand), idx))
        scored.sort(reverse=True)
        return [
            {
                "index": idx,
                "classes": n_cls,
                "big_rock_px": br,
                "sand_px": sand,
            }
            for ( _, n_cls, br, sand), idx in scored[:limit]
        ]

    def inspect_sample(self, model_id, sample_idx):
        info = self.models[model_id]
        model = self.load_model(model_id)
        ds = self.get_test_ds(info["img_size"])
        img_t, mask_t = ds[sample_idx]
        x = img_t.unsqueeze(0).to(self.device)
        y = mask_t.unsqueeze(0).to(self.device)

        acts = {}
        snn_spks = []
        snn_mems = []
        hooks = []

        def reg_act(name, mod):
            def fn(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                acts[name] = t.detach().cpu()
            hooks.append(mod.register_forward_hook(fn))

        if info["arch"] in ("spiking_unet", "spiking_resenc_unet"):
            stages = (
                ["enc1", "enc2", "enc3b", "enc4b", "bb", "dec4", "dec3", "dec2", "dec1"]
                if info["arch"] == "spiking_resenc_unet"
                else ["enc1", "enc2", "enc3", "enc4", "bottleneck", "dec4", "dec3", "dec2", "dec1"]
            )
            for stage in stages:
                reg_act(stage, getattr(model, stage))
            def lif_hook(_m, _inp, out):
                snn_spks.append(out[0].detach().cpu())
                snn_mems.append(out[1].detach().cpu())
            hooks.append(model.enc1.lif2.register_forward_hook(lif_hook))
        elif info["arch"] == "unet":
            for stage in ["enc1", "enc2", "enc3", "enc4", "bottleneck", "dec4", "dec3", "dec2", "dec1"]:
                reg_act(stage, getattr(model, stage))
        else:
            seg = model.model.segformer
            if hasattr(seg, "stages"):
                for i, stg in enumerate(seg.stages):
                    reg_act(f"stage{i+1}", stg)
            else:
                for i, blk in enumerate(seg.encoder.block):
                    reg_act(f"stage{i+1}", blk)
            reg_act("decode_head", model.model.decode_head)

        model.zero_grad(set_to_none=True)
        try:
            logits = model(x)
            loss = self.criterion(logits, y)
            loss.backward()
        finally:
            for h in hooks:
                h.remove()

        pred_np = logits.detach().argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        gt_np = mask_t.numpy().astype(np.uint8)
        gray_u8 = (img_t[0].numpy() * 255).astype(np.uint8)

        # Frame-level IoU and Hazard-Miss stats
        valid = gt_np != 255
        per_class = []
        ious = []
        for c, cname in enumerate(CLASS_NAMES):
            tp = int(((pred_np == c) & (gt_np == c) & valid).sum())
            fp = int(((pred_np == c) & (gt_np != c) & valid).sum())
            fn = int(((pred_np != c) & (gt_np == c) & valid).sum())
            denom = tp + fp + fn
            iou = (tp / denom * 100.0) if denom > 0 else None
            if iou is not None:
                ious.append(iou)
            per_class.append({"class": cname, "tp": tp, "fp": fp, "fn": fn, "iou": round(iou, 2) if iou is not None else None})

        is_haz_gt = valid & ((gt_np == 2) | (gt_np == 3))
        is_safe_pred = (pred_np == 0) | (pred_np == 1)
        is_haz_pred = (pred_np == 2) | (pred_np == 3)
        is_safe_gt = valid & ((gt_np == 0) | (gt_np == 1))
        tp_haz = int((is_haz_gt & is_haz_pred).sum())
        fn_haz = int((is_haz_gt & is_safe_pred).sum())
        fp_haz = int((is_safe_gt & is_haz_pred).sum())
        n_haz = tp_haz + fn_haz
        hm_rate = round((fn_haz / n_haz * 100.0), 2) if n_haz > 0 else 0.0
        frame_miou = round(float(np.mean(ious)), 2) if ious else 0.0

        # Filters & Stage activation previews
        if info["arch"] in ("spiking_unet", "spiking_resenc_unet"):
            filt_w = model.enc1.conv1.weight
        elif info["arch"] == "unet":
            filt_w = model.enc1.net[0].weight
        else:
            seg = model.model.segformer
            if hasattr(seg, "stages"):
                filt_w = seg.stages[0].patch_embeddings.proj.weight
            else:
                filt_w = seg.encoder.patch_embeddings[0].proj.weight
        filt_img = tile_filters_rgb(filt_w)

        stage_maps = []
        for name, tensor in acts.items():
            t = tensor[0]
            if t.ndim == 2:
                # Transformer tokens (N, C)
                side = int(np.sqrt(t.shape[0]))
                m2d = t.abs().mean(dim=-1).reshape(side, side).numpy()
            else:
                m2d = t.abs().mean(dim=0).numpy()
            rgb = heat_to_rgb(m2d, colormap="viridis")
            rgb = np.array(Image.fromarray(rgb).resize((160, 160), Image.Resampling.NEAREST))
            stage_maps.append({"name": name, "shape": list(tensor.shape), "png": arr_to_b64_png(rgb)})

        snn_steps = []
        for t_idx, (sp, mem) in enumerate(zip(snn_spks, snn_mems), start=1):
            sp_2d = sp[0].mean(dim=0).numpy()
            mem_2d = mem[0].mean(dim=0).numpy()
            sp_rgb = np.array(Image.fromarray(heat_to_rgb(sp_2d, colormap="spike")).resize((160, 160), Image.Resampling.NEAREST))
            mem_rgb = np.array(Image.fromarray(heat_to_rgb(mem_2d, colormap="viridis")).resize((160, 160), Image.Resampling.NEAREST))
            snn_steps.append({
                "t": t_idx,
                "firing_rate": round(float(sp.mean().item() * 100.0), 2),
                "spike_png": arr_to_b64_png(sp_rgb),
                "mem_png": arr_to_b64_png(mem_rgb),
            })

        # Layer gradient norms
        grads = []
        for name, param in model.named_parameters():
            if param.grad is not None and param.grad.ndim >= 2 and ("weight" in name):
                if info["arch"] == "segformer" and ("conv" not in name and "proj" not in name and "decode_head" not in name):
                    continue
                grads.append({"layer": name, "norm": float(param.grad.detach().norm().item())})
        if len(grads) > 18:
            step = max(1, len(grads) // 18)
            grads = grads[::step][:18]
        max_g = max((g["norm"] for g in grads), default=1e-8)
        for g in grads:
            g["pct"] = round(min(100.0, g["norm"] / max(max_g, 1e-12) * 100.0), 1)
            g["norm_str"] = f"{g['norm']:.2e}"

        return {
            "model": info,
            "sample_index": sample_idx,
            "loss": round(float(loss.item()), 4),
            "frame_miou": frame_miou,
            "hazard_stats": {
                "tp_haz": tp_haz,
                "fn_haz": fn_haz,
                "fp_haz": fp_haz,
                "n_haz": n_haz,
                "hazard_miss_rate": hm_rate,
            },
            "per_class": per_class,
            "images": {
                "input": arr_to_b64_png(np.stack([gray_u8] * 3, axis=-1)),
                "gt": arr_to_b64_png(make_overlay_rgb(gray_u8, gt_np)),
                "pred": arr_to_b64_png(make_overlay_rgb(gray_u8, pred_np)),
                "hazard_map": arr_to_b64_png(make_hazard_overlap_rgb(gray_u8, gt_np, pred_np)),
                "filters": arr_to_b64_png(filt_img) if filt_img is not None else None,
            },
            "stage_maps": stage_maps,
            "snn_steps": snn_steps,
            "gradients": grads,
        }

    def get_history_and_probe(self, model_id, epoch_idx=None):
        info = self.models[model_id]
        hist = None
        if info["has_history"]:
            with open(info["history_path"]) as f:
                hist = json.load(f)

        probe_payload = None
        if info["has_probe"]:
            data = np.load(info["probe_path"])
            preds_all = data["preds"]  # (E, K, H, W)
            imgs = data["images"]      # (K, H, W)
            masks = data["masks"]      # (K, H, W)
            n_epochs = preds_all.shape[0]
            ep = n_epochs - 1 if epoch_idx is None else max(0, min(n_epochs - 1, int(epoch_idx)))
            frames = []
            for k in range(imgs.shape[0]):
                g = imgs[k]
                gt = masks[k]
                pr = preds_all[ep, k]
                frames.append({
                    "input": arr_to_b64_png(np.stack([g] * 3, axis=-1)),
                    "gt": arr_to_b64_png(make_overlay_rgb(g, gt)),
                    "pred": arr_to_b64_png(make_overlay_rgb(g, pr)),
                    "hazard_map": arr_to_b64_png(make_hazard_overlap_rgb(g, gt, pr)),
                })
            probe_payload = {"num_epochs": n_epochs, "epoch": ep + 1, "frames": frames}

        return {"history": hist, "probe": probe_payload}


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj, code=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/":
                html_path = os.path.join(ROOT, "lens", "index.html")
                with open(html_path, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path == "/api/models":
                engine.discover_checkpoints()
                self._send_json(list(engine.models.values()))
                return

            if parsed.path == "/api/samples":
                img_size = int(qs.get("img_size", [512])[0])
                self._send_json(engine.list_samples(img_size=img_size))
                return

            if parsed.path == "/api/inspect":
                model_id = qs.get("model", [None])[0]
                sample_idx = int(qs.get("sample", [0])[0])
                if not model_id or model_id not in engine.models:
                    self._send_json({"error": "Model not found"}, code=404)
                    return
                self._send_json(engine.inspect_sample(model_id, sample_idx))
                return

            if parsed.path == "/api/history":
                model_id = qs.get("model", [None])[0]
                ep = qs.get("epoch", [None])[0]
                if not model_id or model_id not in engine.models:
                    self._send_json({"error": "Model not found"}, code=404)
                    return
                self._send_json(engine.get_history_and_probe(model_id, ep))
                return

            self._send_json({"error": "Not found"}, code=404)

        def log_message(self, format, *args):
            pass

    return Handler


if __name__ == "__main__":
    eng = SpikeNavLensEngine()
    port = int(os.environ.get("SPIKENAV_LENS_PORT", "8086"))
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(eng))
    print(f"[SpikeNav-Lens] Serving {len(eng.models)} checkpoints at http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
