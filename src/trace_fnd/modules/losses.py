from __future__ import annotations

import torch
import torch.nn.functional as F


def trace_fnd_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    lambda_hyp: float = 0.2,
    lambda_cal: float = 0.05,
    delta_omission: float = 0.7,
    margin: float = 0.3,
) -> dict[str, torch.Tensor]:
    logits = outputs["logits"]
    prob = torch.sigmoid(logits)
    cls = F.binary_cross_entropy_with_logits(logits, labels)
    scores = outputs["hypothesis_scores"]
    # index 0 truth, 1 deception, 2 omission. label 1 means fake.
    m = scores[:, 1] + delta_omission * scores[:, 2] - scores[:, 0]
    y_sign = torch.where(labels > 0.5, torch.ones_like(labels), -torch.ones_like(labels))
    hyp = torch.relu(margin - y_sign * m).mean()
    cal = ((prob - labels) ** 2).mean()
    total = cls + lambda_hyp * hyp + lambda_cal * cal
    return {"total": total, "cls": cls.detach(), "hyp": hyp.detach(), "cal": cal.detach()}
