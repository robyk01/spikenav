import hashlib
import io
import os
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset


class AI4MarsDataset(Dataset):
    """Cached memmap dataset for AI4Mars grayscale NavCam images and masks."""

    def __init__(self, parquet_paths, indices=None, img_size=512, cache_dir=None):
        if not parquet_paths:
            raise ValueError("parquet_paths must be non-empty")

        self.img_size = img_size
        self.indices = list(indices) if indices is not None else None

        if cache_dir is None:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cache_dir = os.path.join(repo_root, "data", "cache")
        os.makedirs(cache_dir, exist_ok=True)

        sig_items = [(os.path.basename(p), os.path.getsize(p)) for p in parquet_paths]
        sig_hash = hashlib.md5(repr((sig_items, img_size)).encode()).hexdigest()[:10]
        prefix = f"ai4mars_{img_size}_{len(parquet_paths)}shards_{sig_hash}"
        imgs_path = os.path.join(cache_dir, f"{prefix}_imgs.npy")
        masks_path = os.path.join(cache_dir, f"{prefix}_masks.npy")

        if not (os.path.exists(imgs_path) and os.path.exists(masks_path)):
            self._build_memmap_cache(parquet_paths, img_size, imgs_path, masks_path)
        else:
            print(f"[Dataset] Using cached memmap ({prefix})", flush=True)

        self.images = np.load(imgs_path, mmap_mode="r")
        self.masks = np.load(masks_path, mmap_mode="r")

    @staticmethod
    def _build_memmap_cache(parquet_paths, img_size, imgs_path, masks_path):
        total = 0
        for p in parquet_paths:
            tbl = pq.read_table(p, columns=["has_labels"])
            total += tbl.filter(tbl["has_labels"]).num_rows
            del tbl
        pa.default_memory_pool().release_unused()

        print(f"[Dataset] Building {img_size}x{img_size} memmap cache for {total} samples...", flush=True)
        tmp_imgs = imgs_path + ".tmp"
        tmp_masks = masks_path + ".tmp"
        imgs_mm = np.lib.format.open_memmap(tmp_imgs, mode="w+", dtype=np.uint8, shape=(total, img_size, img_size))
        masks_mm = np.lib.format.open_memmap(tmp_masks, mode="w+", dtype=np.uint8, shape=(total, img_size, img_size))

        idx = 0
        for shard_idx, p in enumerate(parquet_paths, start=1):
            table = pq.read_table(p, columns=["image", "label_mask", "has_labels"])
            table = table.filter(table["has_labels"])

            for img_cell, mask_cell in zip(table["image"], table["label_mask"]):
                img = Image.open(io.BytesIO(img_cell.as_py()["bytes"])).convert("L").resize(
                    (img_size, img_size), Image.Resampling.BILINEAR
                )
                mask = Image.open(io.BytesIO(mask_cell.as_py()["bytes"])).resize(
                    (img_size, img_size), Image.Resampling.NEAREST
                )
                imgs_mm[idx] = np.array(img, dtype=np.uint8)
                masks_mm[idx] = np.array(mask, dtype=np.uint8)
                idx += 1

            del table
            pa.default_memory_pool().release_unused()
            print(f"  cached shard {shard_idx}/{len(parquet_paths)} ({idx}/{total})", flush=True)

        imgs_mm.flush()
        masks_mm.flush()
        del imgs_mm, masks_mm
        os.replace(tmp_imgs, imgs_path)
        os.replace(tmp_masks, masks_path)

    def __len__(self):
        return len(self.indices) if self.indices is not None else len(self.images)

    def __getitem__(self, index):
        idx = self.indices[index] if self.indices is not None else index
        img_arr = np.array(self.images[idx], dtype=np.float32) / 255.0
        mask_arr = np.array(self.masks[idx], dtype=np.int64)

        img_tensor = torch.from_numpy(img_arr).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask_arr)
        return img_tensor, mask_tensor


def get_dataloaders(
    train_paths,
    test_paths,
    batch_size=8,
    img_size=512,
    val_frac=0.2,
    seed=42,
    num_workers=0,
):
    full = AI4MarsDataset(train_paths, img_size=img_size)
    n = len(full)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    split = int((1 - val_frac) * n)
    train_ds = Subset(full, perm[:split])
    val_ds = Subset(full, perm[split:])
    test_ds = AI4MarsDataset(test_paths, img_size=img_size)

    pin = torch.cuda.is_available()
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
    )
