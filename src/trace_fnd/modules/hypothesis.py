from __future__ import annotations

from trace_fnd.schema import HypothesisSet, NarrativeState, Post


class CompetingHypothesisGenerator:
    """Generate truth/deception/omission hypotheses for a raw post."""

    def generate(self, post: Post, state: NarrativeState) -> HypothesisSet:
        claim = state.claim_text()
        frame = state.frame
        truth = (
            "Truth hypothesis: the text, image, OCR tokens, event time, event location, "
            f"and external evidence all describe the same real event. Core claim: {claim}. "
            f"Frame: {frame.linearize()}."
        )
        deception_types = {
            "text_fabrication": f"The textual claim may fabricate or exaggerate the event: {claim}.",
            "image_manipulation": "The image may be manipulated, generated, cropped, or visually altered.",
            "image_text_mismatch": "The image may depict a different event than the text describes.",
            "temporal_transplant": "The image or event may be old and reused as if it were recent.",
            "spatial_transplant": "The image or event may be from a different location than claimed.",
            "entity_substitution": "The entities in the text may be substituted or misattributed.",
            "causal_distortion": "The text may distort the causal relation among events.",
        }
        deception = "Deception hypothesis: " + " ".join(deception_types.values())
        if state.omission_slots:
            omission = (
                "Omission hypothesis: the post may mislead by omitting key context: "
                + ", ".join(state.omission_slots)
                + "."
            )
        else:
            omission = "Omission hypothesis: no obvious missing slot is detected, but context coverage should be verified."
        return HypothesisSet(truth=truth, deception=deception, omission=omission, deception_types=deception_types)
