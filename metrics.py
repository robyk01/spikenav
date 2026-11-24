import torch

class SegmentationMetrics:
    def __init__(self, num_classes=4, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.tp = torch.zeros(self.num_classes, dtype=torch.long)
        self.fp = torch.zeros(self.num_classes, dtype=torch.long)
        self.fn = torch.zeros(self.num_classes, dtype=torch.long)
        self.total_valid = 0

    @torch.no_grad()
    def update(self, logits, targets): # logits: (B, 4, H, W), targets: (B, H, W)
        preds = logits.argmax(dim=1)
        valid = targets != self.ignore_index
        preds = preds[valid]
        targets = targets[valid]

        self.total_valid += targets.numel()

        for c in range(self.num_classes):
            self.tp[c] += ((preds == c) & (targets == c)).sum().item()
            self.fp[c] += ((preds == c) & (targets != c)).sum().item()
            self.fn[c] += ((preds != c) & (targets == c)).sum().item()

    def compute(self): # returns dict: mIoU, per-class IoU, pixel_acc
        iou = torch.full((self.num_classes,), float("nan"), dtype=torch.float32)
        for c in range(self.num_classes):
            union = (self.fp[c] + self.fn[c] + self.tp[c])
            if union > 0:
                iou[c] = self.tp[c].float() / union.float()

        miou = torch.nanmean(iou).item() if not torch.isnan(iou).all() else 0.0
        pixel_acc = (
            self.tp.sum().item() / self.total_valid if self.total_valid > 0 else 0.0
        )

        return {
            "mIoU": miou,
            "per-class_iou": iou.tolist(),
            "pixel_acc": pixel_acc
        }