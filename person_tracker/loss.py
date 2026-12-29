import torch
import torch.nn as nn
import torch.nn.functional as F
import config


class GridDetectionLoss(nn.Module):
    def __init__(self, lambda_obj: float = 1.0, lambda_noobj: float = 0.5, lambda_box: float = 5.0):
        super().__init__()
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_box = lambda_box

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # preds, targets: (B, 5, H, W) -> [obj, dx, dy, w, h]
        pred_obj = preds[:, 0, :, :]
        tgt_obj = targets[:, 0, :, :]

        if config.MODEL_OUTPUT_IS_LOGITS:
            bce = F.binary_cross_entropy_with_logits(pred_obj, tgt_obj, reduction="none")
            pred_box = torch.sigmoid(preds[:, 1:5, :, :])
        else:
            bce = F.binary_cross_entropy(pred_obj.clamp(1e-6, 1.0 - 1e-6), tgt_obj, reduction="none")
            pred_box = preds[:, 1:5, :, :]

        num_pos = tgt_obj.sum().clamp(min=1.0)
        num_neg = (1.0 - tgt_obj).sum().clamp(min=1.0)

        loss_obj = (bce * tgt_obj).sum() / num_pos
        loss_noobj = (bce * (1.0 - tgt_obj)).sum() / num_neg

        mask = tgt_obj.unsqueeze(1)  # (B, 1, H, W)
        loss_box = (F.smooth_l1_loss(pred_box, targets[:, 1:5, :, :], reduction="none") * mask).sum() / (num_pos * 4.0)

        return self.lambda_obj * loss_obj + self.lambda_noobj * loss_noobj + self.lambda_box * loss_box