from __future__ import annotations

from trace_fnd.schema import DebateTrace, EvidenceCard, HypothesisSet


class EvidenceContractDebater:
    """Constrained debate using only EvidenceCards.

    The debate trace is intentionally extractive and auditable. It avoids free-form
    facts that cannot be traced back to retrieved evidence.
    """

    def debate(self, evidence: list[EvidenceCard], hypotheses: HypothesisSet) -> DebateTrace:
        support = [e for e in evidence if e.stance == "support"]
        counter = [e for e in evidence if e.stance in {"refute", "weaken", "missing"}]
        uncertain = [e for e in evidence if e.stance == "uncertain"]
        aff_lines = []
        for e in support[:3]:
            aff_lines.append(f"Evidence {e.evidence_id} supports the truth hypothesis: {e.text[:240]}")
        if not aff_lines:
            aff_lines.append("No strong support evidence card was retrieved for the truth hypothesis.")
        con_lines = []
        for e in counter[:3]:
            con_lines.append(f"Evidence {e.evidence_id} supports deception or omission concerns: {e.text[:240]}")
        if not con_lines:
            con_lines.append("No strong refuting or omission evidence card was retrieved.")
        mod = [
            f"Debate is restricted to {len(evidence)} evidence cards.",
            f"Uncertain evidence cards: {len(uncertain)}.",
            "Unsupported external assertions are not allowed in the final explanation.",
        ]
        return DebateTrace(affirmative=aff_lines, counter=con_lines, moderator_notes=mod)
