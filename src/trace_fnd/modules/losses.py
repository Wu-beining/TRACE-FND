from __future__ import annotations

import torch
import torch.nn.functional as F


def trace_fnd_loss(outputs, labels, lambda_hyp=0.50, lambda_cal=0.10, *, margin=0.3,
                   stance_labels=None, lambda_stance=0.30, teacher=None, lambda_distill=0.20):
    logits = outputs["logits"]
    scores = outputs["hypothesis_scores"]
    cls = F.binary_cross_entropy_with_logits(logits, labels)
    if teacher is not None:
        t = teacher["logits"].detach()
        p = t.sigmoid()
        kl = p * (F.logsigmoid(t) - F.logsigmoid(logits))
        kl += (1 - p) * (F.logsigmoid(-t) - F.logsigmoid(-logits))
        distance = (scores - teacher["hypothesis_scores"].detach()).square().sum(dim=-1)
        distill = (kl + distance).mean()
        return {"total": cls + lambda_distill * distill, "cls": cls.detach(), "distill": distill.detach()}
    gap = scores[:, 1:].amax(dim=1) - scores[:, 0]
    hyp = F.relu(margin - (2 * labels - 1) * gap).mean()
    cal = (logits.sigmoid() - labels).square().mean()
    stance = logits.new_zeros(())
    if stance_labels is not None and stance_labels.numel():
        stance = F.cross_entropy(outputs["stance_logits"], stance_labels)
    total = cls + lambda_stance * stance + lambda_hyp * hyp + lambda_cal * cal
    return {"total": total, "cls": cls.detach(), "hyp": hyp.detach(),
            "cal": cal.detach(), "stance": stance.detach()}
