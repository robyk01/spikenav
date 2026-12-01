import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

class SegFormerB0(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b0",
            num_labels=num_classes
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        # x: (B, 1, 512, 512)
        x = x.repeat(1, 3, 1, 1) # (B, 3, 512, 512)

        x = (x - self.mean) / self.std # normalization

        logits = self.model(pixel_values=x).logits # (B, 4, 128, 128)

        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False) # upsample to (B, 4, 512, 512)

 