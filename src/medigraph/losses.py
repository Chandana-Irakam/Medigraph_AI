import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedFocalLoss(nn.Module):
    """loss = sum(mask * focal(logit, label)) / sum(mask)        (PPT slide 11)

    mode:
      masked_focal  focal term, unknown labels ignored       (proposed)
      masked_bce    plain BCE, unknown labels ignored        (ablation)
      naive_focal   unknown treated as negative (mask forced to 1)   (ablation: shows why masking matters)
    """

    def __init__(self, mode="masked_focal", gamma=2.0, alpha=0.5, smoothing=0.0):
        super().__init__()
        self.mode, self.gamma, self.alpha, self.smoothing = mode, gamma, alpha, smoothing

    def forward(self, logits, y, m):
        logits, y, m = logits.float(), y.float(), m.float()
        if self.mode == "naive_focal":
            m = torch.ones_like(m)
        y_t = y * (1 - self.smoothing) + 0.5 * self.smoothing if self.smoothing > 0 else y
        bce = F.binary_cross_entropy_with_logits(logits, y_t, reduction="none")
        if self.mode == "masked_bce":
            per = bce
        else:
            p = torch.sigmoid(logits)
            pt = p * y + (1 - p) * (1 - y)
            a = self.alpha * y + (1 - self.alpha) * (1 - y)
            per = 2 * a * (1 - pt).clamp(min=0) ** self.gamma * bce      # 2*alpha keeps scale ~ BCE when alpha=0.5
        return (per * m).sum() / m.sum().clamp(min=1.0)
