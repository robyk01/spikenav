import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftDiceLoss(nn.Module):
    def __init__(self, num_classes=4, ignore_index=255, eps=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, logits, targets):
        '''
        inputs:
            logits: tensor of shape (B, 4, H, W)
            targets: tensor of shape (B, H, W)
        outputs:
            loss: scalar tensor of shape ()
        '''
        valid = targets != self.ignore_index # (B, H, W)
        if valid.sum() == 0:
            return logits.sum() * 0.0 # so gradients can still backprop
        
        logits = logits.permute(0, 2, 3, 1) # reorders (B, 4, H, W) -> (B, H, W, 4) so first 3 axes match valid
        logits = logits[valid]      # (B, H, W, 4) -> (N_valid, 4)
        targets = targets[valid]    # (B, H, W) -> (N_valid)

        probs = torch.softmax(logits, dim=-1) # (N_valid, 4)
        one_hot = F.one_hot(targets, num_classes=4).float() # (N_valid, 4)

        numer = (probs * one_hot).sum(dim=0) # (4,) - summation collapses the rows (N_valid)
        denom = probs.sum(dim=0) + one_hot.sum(dim=0) # (4,)
        dicesoft = (2 * numer + self.eps) / (denom + self.eps) # (4,)

        return 1 - dicesoft.mean() # ()

class CombinedLoss(nn.Module):
    def __init__(self, ce_weight=0.5, sd_weight=0.5, ignore_index=255):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.sd = SoftDiceLoss(ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.sd_weight = sd_weight
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        sd_loss = self.sd(logits, targets)

        return self.ce_weight * ce_loss + self.sd_weight * sd_loss