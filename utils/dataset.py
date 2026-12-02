import io
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

class AI4MarsDataset(Dataset):
    def __init__(self, parquet_paths, indices=None, img_size=512):
        self.images = []
        self.masks = []
        for p in parquet_paths:
            table = pq.read_table(p, columns=["image", "label_mask", "has_labels"])
            table = table.filter(table["has_labels"])

            for img, mask in zip(table["image"], table["label_mask"]):
                self.images.append(img.as_py()["bytes"])
                self.masks.append(mask.as_py()["bytes"])
            del table
            pa.default_memory_pool().release_unused()

        if indices is not None:
            self.images = [self.images[i] for i in indices]
            self.masks = [self.masks[i] for i in indices]

        self.img_size = img_size


    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        # raw png
        img_bytes = self.images[index]
        mask_byes = self.masks[index]

        # open and resize (smooth for photo, exact pixel for mask)
        img = Image.open(io.BytesIO(img_bytes)).convert("L").resize(
            (self.img_size, self.img_size), Image.Resampling.BILINEAR
        )

        mask = Image.open(io.BytesIO(mask_byes)).resize(
            (self.img_size, self.img_size), Image.Resampling.NEAREST
        )

        # convert to numpy -> torch tensors
        img_arr = np.array(img, dtype=np.float32) / 255.0 # (512, 512) scaled to [0, 1]
        mask_arr = np.array(mask, dtype=np.int64) # (512, 512) raw IDs (0, 1, 2, 3, 255)

        img_tensor = torch.from_numpy(img_arr).unsqueeze(0) # add channel dim -> (1, 512, 512)
        mask_tensor = torch.from_numpy(mask_arr)

        return img_tensor, mask_tensor



def get_dataloaders(
          train_paths,
          test_paths,
          batch_size=8,
          img_size=512,
          val_frac=0.2,
          seed=42,
          num_workers=0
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


