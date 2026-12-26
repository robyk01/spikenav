import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ConvNextV2Model

class ConvNextV2(nn.Module):
    def __init__(self, num_classes=4, embed_dim=256):
        super().__init__()
        self.model = ConvNextV2Model.from_pretrained("facebook/convnextv2-atto-1k-224")
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        in_channels = self.model.config.hidden_sizes # [40, 80, 160, 320]
        self.projs = nn.ModuleList(
            [nn.Conv2d(c, embed_dim, kernel_size=1) for c in in_channels]
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(in_channels), embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

        self.classifier = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, x):
        orig_size = x.shape[-2:]
        x = x.repeat(1, 3, 1, 1)

        x = (x - self.mean) / self.std

        # 4 stage feature maps: (B,40,128,128), (B,80,64,64), (B,160,32,32), (B,320,16,16)
        hs = self.model(pixel_values=x, output_hidden_states=True).hidden_states[1:]
        target_size = hs[0].shape[-2:]

        outs = [
            F.interpolate(proj(feat), size=target_size, mode="bilinear", align_corners=False)
            for proj, feat in zip(self.projs, hs)
        ]

        fused = self.fuse(torch.cat(outs, dim=1))
        logits = self.classifier(fused)

        return F.interpolate(logits, size=orig_size, mode="bilinear", align_corners=False)