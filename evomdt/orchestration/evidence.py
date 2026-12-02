"""A7: sufficiency-driven retrieval with plan-triggered search and a complete provenance ledger (gap G7).

Three triggers: initial (one query per evidence need from the profiler), need gap (deepen only uncovered needs),
and plan gap (once Treatment exists, search again for each therapy action lacking support, filtered by source
type). Coverage uses the raw dense cosine, not the per-query min-max hybrid score (finding F15). The ledger
records every retrieved atom, the text actually shown to each agent (finding F16), and support judgements: a
citation alone is not support (finding F17).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..config import EvidenceConfig
from ..evaluation import PRIORITY_WEIGHTS
from ..retrieval import EvidenceSnippet, KnowledgeBase
from .audit import AuditLog
from .lexicon import Lexicon
from .schemas import BLOCKABLE_INTENTS, EvidenceNeed, EvidenceRecord, StructuredAction, SupportJudgement

SUPPORT_VALUE = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0}


class EvidenceLedger:
    def __init__(self) -> None:
        self.records: list[EvidenceRecord] = []
        self.snippets: dict[str, EvidenceSnippet] = {}
        self.support: list[SupportJudgement] = []

    def add(self, snippet: EvidenceSnippet, *, round_no: int, trigger: str, query: str, need_id: str | None, rank: int) -> None:
        self.snippets.setdefault(snippet.evidence_id, snippet)
        self.records.append(
            EvidenceRecord(
                evidence_id=snippet.evidence_id, source_id=snippet.source_id, source_type=snippet.source_type, round=round_no,
                trigger=trigger, query=query[:400], need_id=need_id, rank=rank, dense_cosine=snippet.dense_cosine,
                hybrid_score=snippet.score, text_chars=len(snippet.text),
            )
        )

    @property
    def ids(self) -> set[str]:
        return set(self.snippets)

    def render(self, evidence_ids: Iterable[str], consumer: str, max_chars: int) -> str:
        """Render atoms for one agent and record exactly how many characters it saw."""
        blocks = []
        for evidence_id in dict.fromkeys(evidence_ids):
            item = self.snippets.get(evidence_id)
            if item is None:
                continue
            shown = item.text[:max_chars]
            for record in self.records:
                if record.evidence_id == evidence_id:
                    record.rendered_chars = max(record.rendered_chars, len(shown))
                    if consumer not in record.consumers:
                        record.consumers.append(consumer)
            grade = f"; grade: {item.evidence_grade}" if item.evidence_grade else ""
            blocks.append(f"[{item.evidence_id}] {item.title} | {item.anchor} | version {item.version} | {item.source_type}{grade}\n{shown}")
        return "\n\n".join(blocks)

    def support_of(self, action_id: str) -> str | None:
        verdicts = [j.verdict for j in self.support if j.action_id == action_id]
        if not verdicts:
            return None
        return max(verdicts, key=lambda v: SUPPORT_VALUE[v])


def mmr_select(kb: KnowledgeBase, candidates: list[EvidenceSnippet], k: int, lam: float) -> list[EvidenceSnippet]:
    """Maximum marginal relevance: relevance is the raw cosine, redundancy the cosine to atoms already chosen."""
    chosen: list[EvidenceSnippet] = []
    pool = list(candidates)
    while pool and len(chosen) < k:
        def value(item: EvidenceSnippet) -> float:
            relevance = item.dense_cosine if item.dense_cosine is not None else item.score
            if not chosen:
                return relevance
            vector = kb.vector(item.evidence_id)
            redundancy = max(float(np.dot(vector, kb.vector(c.evidence_id))) for c in chosen)
            return lam * relevance - (1 - lam) * redundancy

        best = max(pool, key=value)
        chosen.append(best)
        pool.remove(best)
    return chosen


@dataclass
class RetrievalRound:
    results: dict[str, list[EvidenceSnippet]] = field(default_factory=dict)
    coverage: float = 0.0
    covered: dict[str, bool] = field(default_factory=dict)


class EvidenceEngine:
    def __init__(self, kb: KnowledgeBase | None, cfg: EvidenceConfig, ledger: EvidenceLedger, audit: AuditLog, *, cancer: str | None, lexicon: Lexicon):
        self.kb = kb
        self.cfg = cfg
        self.ledger = ledger
        self.audit = audit
        self.cancer = cancer
        self.lexicon = lexicon
        self.round = 0

    def _search(self, query: str, depth: int, source_types: list[str] | None, need_id: str | None, trigger: str) -> list[EvidenceSnippet]:
        if self.kb is None:
            return []
        candidates = self.kb.search(query, top_k=min(depth * 2, self.cfg.max_depth * 2), cancer=self.cancer, source_types=set(source_types) if source_types else None)
        picked = mmr_select(self.kb, candidates, min(depth, self.cfg.max_depth), self.cfg.mmr_lambda)
        for rank, snippet in enumerate(picked):
            self.ledger.add(snippet, round_no=self.round, trigger=trigger, query=query, need_id=need_id, rank=rank)
        return picked

    def need_covered(self, need: EvidenceNeed, snippets: list[EvidenceSnippet]) -> bool:
        wanted = set(need.source_types) or None
        return any((wanted is None or s.source_type in wanted) and (s.dense_cosine or 0.0) >= self.cfg.tau for s in snippets)

    def coverage(self, needs: list[EvidenceNeed], results: dict[str, list[EvidenceSnippet]]) -> tuple[float, dict[str, bool]]:
        covered = {n.need_id: self.need_covered(n, results.get(n.need_id, [])) for n in needs}
        total = sum(n.weight for n in needs) or 1.0
        return round(sum(n.weight for n in needs if covered[n.need_id]) / total, 4), covered

    def sufficiency_loop(self, needs: list[EvidenceNeed], risk_level: str, target: float) -> RetrievalRound:
        """Initial retrieval by need, then deepen only uncovered needs until coverage meets the target, the gain
        falls under min_gain, max_rounds have run, or there is nothing left to deepen."""
        depth = {n.need_id: self.cfg.depth.get(risk_level, 5) for n in needs}
        state = RetrievalRound()
        self.round += 1
        for need in needs:
            state.results[need.need_id] = self._search(need.query, depth[need.need_id], need.source_types, need.need_id, "initial")
        state.coverage, state.covered = self.coverage(needs, state.results)
        self.audit.append("retrieval", trigger="initial", round=self.round, needs=len(needs), atoms=sum(len(v) for v in state.results.values()),
                          coverage_after=state.coverage, uncovered=[k for k, v in state.covered.items() if not v])
        rounds = 1
        while state.coverage < target and rounds < self.cfg.max_rounds:
            uncovered = [n for n in needs if not state.covered[n.need_id] and depth[n.need_id] < self.cfg.max_depth]
            if not uncovered:
                break
            before = state.coverage
            self.round += 1
            for need in uncovered:
                depth[need.need_id] = min(self.cfg.max_depth, depth[need.need_id] + 2)
                found = self._search(need.query, depth[need.need_id], need.source_types, need.need_id, "need_gap")
                known = {s.evidence_id for s in state.results[need.need_id]}
                state.results[need.need_id] += [s for s in found if s.evidence_id not in known]
            state.coverage, state.covered = self.coverage(needs, state.results)
            rounds += 1
            self.audit.append("retrieval", trigger="need_gap", round=self.round, deepened=[n.need_id for n in uncovered],
                              coverage_before=before, coverage_after=state.coverage)
            if state.coverage - before < self.cfg.min_gain:
                break
        return state

    def plan_gap(self, actions: list[StructuredAction], *, trigger: str = "plan_gap", widen: bool = False) -> dict[str, list[EvidenceSnippet]]:
        """Search from the actual proposal: labels for drugs, guidelines for indications."""
        self.round += 1
        found: dict[str, list[EvidenceSnippet]] = {}
        for action in actions:
            drugs = [c for c in action.concepts if c in self.lexicon.drug_ids]
            query = f"{action.text} {' '.join(c.replace('_', ' ') for c in drugs)} {(self.cancer or '')}".strip()
            depth = 5 if widen else 3
            hits: list[EvidenceSnippet] = []
            if widen:
                hits += self._search(query, depth, None, None, trigger)
            else:
                if drugs:
                    hits += self._search(query + " indications and usage", depth, ["drug_label"], None, trigger)
                hits += self._search(query + " recommended", depth, ["guideline"], None, trigger)
            found[action.action_id] = hits
        self.audit.append("retrieval", trigger=trigger, round=self.round, actions=[a.action_id for a in actions],
                          atoms=sum(len(v) for v in found.values()), widened=widen)
        return found

    def lexical_support(self, action: StructuredAction, snippet: EvidenceSnippet) -> str:
        """Deterministic support: concept named in the atom AND raw cosine of action vs atom at least tau."""
        names: list[str] = []
        for concept in action.concepts:
            names += self.lexicon.drugs.get(concept, []) + self.lexicon.procedures.get(concept, [])
        text = snippet.text.lower()
        named = any(re.search(rf"(?<![a-z0-9]){re.escape(n.lower())}(?![a-z0-9])", text) for n in names)
        similar = False
        if self.kb is not None:
            similar = float(np.dot(self.kb.encode(action.text), self.kb.vector(snippet.evidence_id))) >= self.cfg.tau
        if named and similar:
            return "supported"
        if named or similar:
            return "partial"
        return "unsupported"


def therapy_actions(plan: list[StructuredAction]) -> list[StructuredAction]:
    return [a for a in plan if a.intent in BLOCKABLE_INTENTS]


def evidence_coverage(plan: list[StructuredAction], ledger: EvidenceLedger) -> tuple[float, int, dict[str, str | None]]:
    """sum(pi_i * s_i) / sum(pi_i) over therapy actions (all actions if there are none), with s = 1 supported,
    0.5 partial, 0 otherwise. Returns (coverage, therapy actions lacking support, per-action support)."""
    scope = therapy_actions(plan) or plan
    support = {a.action_id: ledger.support_of(a.action_id) for a in scope}
    total = sum(PRIORITY_WEIGHTS.get(a.priority, 0.2) for a in scope) or 1.0
    value = sum(PRIORITY_WEIGHTS.get(a.priority, 0.2) * SUPPORT_VALUE.get(support[a.action_id] or "unsupported", 0.0) for a in scope)
    uncovered = sum(1 for a in therapy_actions(plan) if (support.get(a.action_id) or "unsupported") == "unsupported")
    return round(value / total, 4), uncovered, support
