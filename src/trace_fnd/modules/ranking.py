from __future__ import annotations

import math
import re
from urllib.parse import unquote, urlsplit

import torch
from torch.nn import functional as F

from trace_fnd.modules.agents import LABELS
from trace_fnd.utils.text import parse_date


LEAK = re.compile(
    r"\b(?:leaderboard|ground[ _-]?truth|gold[ _-]?(?:labels?|annotations?)|"
    r"(?:train|test|val|dev|validation)[ _-]?(?:labels?|split|annotations?)|"
    r"benchmark[ _-](?:page|dataset|results)|(?:fakeddit|multi[ _-]?fake[ _-]?detective|weibo[ _-]?2017))\b|"
    r'''\b(?:label|split|class)["']?\s*[:=]\s*["']?(?:[0-3]|real|fake|true|false|test|train|val|dev|validation)\b|'''
    r"真实标签|金标准标注|测试集标签|数据集划分|排行榜", re.I)


def leakage(card, domains):
    host = (urlsplit(card.url or "").hostname or "").lower().rstrip(".")
    if any(host == d or host.endswith("." + d) for d in map(str.lower, domains)):
        return True
    return bool(card.metadata.get("leakage_risk") or LEAK.search(
        f"{card.source} {unquote(card.url or '')} {card.text}"))


def direction(probs, target, trust, temporal):
    delta = (probs[0] - probs[1]) * trust * temporal
    return {"claim": (delta, -delta, 0.0), "deception": (-delta, delta, 0.0),
            "omission": (-delta, 0.0, delta)}[target]


def entropy(logits):
    offset = max(logits)
    weights = [math.exp(x - offset) for x in logits]
    total = sum(weights)
    return -sum(w / total * math.log(w / total) for w in weights if w)


def _prior(card, post_time):
    values = card.metadata.get("trust_components")
    if values is not None:
        card.reliability = sum(w * float(values[k]) for w, k in
                               zip((0.35, 0.30, 0.20, 0.15), ("type", "domain", "meta", "corrob")))
    card.reliability = max(0.0, min(1.0, card.reliability))
    stamp = parse_date(card.timestamp)
    if stamp and post_time:
        age = max(0, (post_time - stamp).total_seconds() / 86400)
        card.freshness = math.exp(-age / (7 if card.modality in {"social", "memory"} else 30))
    card.freshness = max(0.0, min(1.0, card.freshness))


def _provided(card):
    p = card.metadata.get("stance_probs")
    if p is None:
        label = {"weaken": "refute"}.get(card.stance, card.stance)
        return [float(k == (label if label in LABELS else "neutral")) for k in LABELS]
    if len(p) != 3 or not all(0 <= x <= 1 for x in p) or not math.isclose(sum(p), 1.0, abs_tol=1e-5):
        raise ValueError("Invalid stance probabilities")
    return p


@torch.no_grad()
def rank(cards, post, state, hypotheses, encoders, head, agents, supervise, limit, image):
    if not cards:
        return [], []
    texts = [card.text for card in cards]
    targets = {"claim": state.claim_text(), "deception": hypotheses.deception, "omission": hypotheses.omission}
    kinds = [card.metadata["target"] for card in cards]
    targets_h = encoders.encode_text(list(targets.values()))
    target = torch.stack([targets_h[list(targets).index(k)] for k in kinds])
    evidence = encoders.encode_text(texts)
    text_sim = F.cosine_similarity(evidence, encoders.encode_text(post.text).unsqueeze(0)).clamp(0, 1).tolist()
    clip_sim = encoders.image.similarities(texts, image)
    pairs = []
    if head is not None:
        features = torch.cat([target, evidence, target * evidence, (target - evidence).abs()], dim=1)
        probabilities = head(features.to(head.weight.device)).softmax(1).cpu().tolist()
        if supervise:
            for feature, text, kind in zip(features, texts, kinds):
                label = agents.pseudo_label(text, targets[kind])
                if label is not None:
                    pairs.append((feature, label))
    else:
        probabilities = [_provided(c) for c in cards]
    post_time = parse_date(post.metadata.get("timestamp"))
    selected = []
    for r in sorted({c.metadata["round"] for c in cards}):
        totals = [sum(cards[j].metadata["eta"][k] for j in selected) for k in range(3)]
        base = entropy(totals)
        candidates = []
        for i, card in enumerate(cards):
            if card.metadata["round"] != r:
                continue
            _prior(card, post_time)
            p = probabilities[i]
            target_stance = LABELS[p.index(max(p))]
            card.metadata["target_stance"] = target_stance
            card.stance = "uncertain" if target_stance == "neutral" else target_stance
            if kinds[i] != "claim":
                if target_stance == "support":
                    card.stance = "missing" if kinds[i] == "omission" else "refute"
                elif target_stance == "refute":
                    card.stance = "support"
            eta = direction(p, kinds[i], card.reliability, card.metadata["temporal_weight"])
            after = entropy([a + b for a, b in zip(totals, eta)])
            disc = max(0.0, base - after) / math.log(3)
            rel = (text_sim[i] + clip_sim[i]) / 2
            dup = max((float(F.cosine_similarity(evidence[j], evidence[i], dim=0)) for j in selected), default=0)
            novelty = 1 - min(1, max(0, dup))
            card.metadata.update(eta=eta, stance_probs=p, disc=disc, relevance=rel, novelty=novelty)
            card.discriminative_weight = (0.75 * disc + rel + 0.85 * novelty
                                          + 0.50 * card.freshness + 0.70 * card.reliability)
            candidates.append(i)
        selected = sorted(selected + candidates, key=lambda j: cards[j].discriminative_weight, reverse=True)[:limit]
    return [cards[i] for i in selected], pairs
