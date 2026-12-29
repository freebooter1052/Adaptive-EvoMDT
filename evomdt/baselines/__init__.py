"""Comparison systems for oncology plan tasks. One file per system; ``BaselineSystem`` runs any of them on one case.

  B1-L       one call, no retrieval, no agents: the cost floor
  B1-S       one strong call: the dossier, the evidence all EvoMDT specialists would retrieve, all roles in one prompt
  B1-S+      B1-S, then the deterministic safety rules, then one self-check (single.py)
  SCRA       the conference policy on the original EvoMDT agents (scra.py)
  MedAgents  Tang et al., Findings of ACL 2024 (medagents.py)
  MDAgents   Kim et al., NeurIPS 2024 (mdagents.py)
  TAO        Tiered Agentic Oversight, Kim et al., 2025 (tao.py)

Every system returns the same output: ``coordinator_decision.final_plan`` is a non-empty list of plan actions.

MedAgents, MDAgents and TAO are re-implementations of the published protocols, checked against the authors' code. They
are not the authors' code and must be described that way. Adaptations, the same for all three:
* The task is the case dossier and its question; steps that only analyse answer options are left out.
* Every step returns JSON, because the shared provider requests JSON output. Prompts are our own wording.
* The last step is the B1-S prompt plus the team's deliberation. Each method therefore ends with the same evidence and
  plan schema as B1-S, so a difference from B1-S comes from the collaboration, not from the inputs. Deliberation
  itself runs without retrieval, as published.
* No few-shot examples: the originals draw them from the multiple-choice training sets.
Only SCRA has a release gate. For every other system here each output counts as released.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

from ..config import AppConfig, BaselinesConfig
from ..evolution import initial_state
from ..models import CaseDossier, EvolutionState
from ..pipeline import _bind_output_citations
from ..prompts import case_prompt_payload
from ..retrieval import EvidenceSnippet, KnowledgeBase, retrieve_for_role
from . import mdagents, medagents, scra, single, tao
from .common import Session, decide

METHODS = ("B1-L", "B1-S", "B1-S+", "SCRA", "MedAgents", "MDAgents", "TAO")
EVIDENCE_ROLES = ("diagnostic", "treatment", "safety", "monitoring")
DELIBERATION = {"MedAgents": medagents.deliberate, "MDAgents": mdagents.deliberate, "TAO": tao.deliberate}


class BaselineSystem:
    def __init__(self, config: AppConfig, provider_factory: Callable[[str], Any], knowledge_base: KnowledgeBase | None = None, state: EvolutionState | None = None):
        self.config = config
        self.settings: BaselinesConfig = config.baselines
        self.provider_factory = provider_factory
        self.knowledge_base = knowledge_base
        self.state = state or initial_state(config)  # Used by SCRA only: the other systems have no evolved prompts.

    async def run_case(self, case: CaseDossier, method: str) -> dict:
        if method not in METHODS:
            raise ValueError(f"unknown baseline '{method}'")
        if case.task_type != "plan_eval":
            raise ValueError("comparison systems run oncology plan tasks only")
        started = time.perf_counter()
        session = Session(self.provider_factory(self.config.tier2_key))
        task = json.dumps(case_prompt_payload(case), ensure_ascii=False, indent=1)
        trace: dict[str, Any] = {}
        status, roles, dropped = "RELEASED", [], 0
        if method == "SCRA":
            output, status, roles, found, dropped = await scra.run(session, self.config, self.state, self.knowledge_base, case, trace)
            evidence = list(found.values())
        elif method == "B1-L":
            evidence = []
            output = await single.run_plain(session, case, task)
            dropped = _bind_output_citations(output, {})
        else:
            evidence = await asyncio.to_thread(self._evidence, case) if self.knowledge_base is not None else None
            if method == "B1-S+":
                output, dropped = await single.run_checked(session, self.config, case, task, evidence, trace)
            else:
                deliberation = await DELIBERATION[method](session, self.settings, task, trace) if method in DELIBERATION else None
                output = await decide(session, case, task, evidence, deliberation)
                dropped = _bind_output_citations(output, {e.evidence_id: e for e in evidence or []})
        if not output.final_plan and status == "RELEASED":
            status = "HUMAN_REVIEW"  # The rules removed everything: there is no plan to release.
        return {
            "kind": "baseline", "method": method, "case_id": case.case_id, "status": status, "roles": roles, "final_answer": output.final_answer,
            "coordinator_decision": output.model_dump(mode="json"), "evidence_ids": [e.evidence_id for e in evidence or []],
            "dropped_citations": dropped, "trace": trace, "attempts": session.attempts, "llm_calls": session.calls,
            "total_tokens": sum(a["tokens"] for a in session.attempts), "settings": self.settings.model_dump(), "config_hash": self.config.config_hash(),
            "duration_seconds": round(time.perf_counter() - started, 3),
        }

    def _evidence(self, case: CaseDossier) -> list[EvidenceSnippet]:
        """The union of what the five-agent system retrieves for its four specialists."""
        hits = [h for role in EVIDENCE_ROLES for h in retrieve_for_role(self.knowledge_base, case, role, self.config.retrieval.top_k)]
        return list({h.evidence_id: h for h in hits}.values())
