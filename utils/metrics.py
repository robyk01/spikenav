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

        self.hazard_true = 0
        self.hazard_missed = 0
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

        is_hazard_gt = (targets == 2) | (targets == 3) # true Sand or Big Rock
        is_safe_pred = (preds == 0) | (preds == 1) # predicted Soil or Bedrock
        self.hazard_true += is_hazard_gt.sum().item()
        self.hazard_missed += (is_hazard_gt & is_safe_pred).sum().item()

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
        hazard_miss_rate = (
            self.hazard_missed / self.hazard_true if self.hazard_true > 0 else 0.0
        )

        return {
            "mIoU": miou,
            "per-class_iou": iou.tolist(),
            "pixel_acc": pixel_acc,
            "hazard_miss_rate": hazard_miss_rate
        }