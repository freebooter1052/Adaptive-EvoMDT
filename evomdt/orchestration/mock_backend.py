"""A scriptable OpenAI-compatible mock server for orchestration, safety and budget tests (no network, no cost).

``MockServer`` stands behind the real ``OpenAIChatProvider`` (through ``MockClient``), so tests exercise the real
attempt loop. It detects the calling role from the prompt, returns role-appropriate structured JSON, injects
failures (429, timeout, parse error, truncation, server error), models token usage, and keeps a provider-side
token counter and a copy of every payload (for I9 reconciliation and the I11 canary scan).
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

from ..config import LLMConfig
from ..llm import OpenAIChatProvider

EVIDENCE_ID = re.compile(r"\[(E[0-9a-f]{8})\]")
ROLE_LINE = re.compile(r"^Role: (\w+)", re.M)


class MockRateLimit(Exception):
    status_code = 429


class MockServerError(Exception):
    status_code = 500


DEFAULT_PLAN = [
    {"action": "Start R-CHOP every 21 days for 6 cycles", "intent": "give", "concepts": ["R-CHOP"], "priority": 1},
    {"action": "Monitor CBC before each cycle", "intent": "monitor", "concepts": [], "priority": 2},
]


@dataclass
class MockScenario:
    """What each role answers, and how attempts fail. Failure codes: ok, 429, timeout, parse, truncate, error."""

    treatment_plan: list[dict] = field(default_factory=lambda: [dict(a) for a in DEFAULT_PLAN])
    replacement_plan: list[dict] | None = None  # Treatment's answer on any later call (the replace-action remedy).
    safety_blocks: list[dict] = field(default_factory=list)
    safety_blocks_on_replacement: list[dict] = field(default_factory=list)
    safety_actions: list[dict] = field(default_factory=list)  # Candidate actions Safety lists (counts toward text agreement).
    safety_required: list[dict] = field(default_factory=list)
    release_blocks: list[dict] = field(default_factory=list)
    release_required: list[dict] = field(default_factory=list)  # Protective actions the release review asks to add.
    monitoring_actions: list[dict] = field(default_factory=lambda: [{"action": "Monitor CBC and LFTs before each R-CHOP cycle", "intent": "monitor", "priority": 2}])
    diagnostic_actions: list[dict] = field(default_factory=lambda: [{"action": "Confirm stage with PET-CT", "intent": "test", "priority": 1}])
    confidence: dict[str, float] = field(default_factory=lambda: {"diagnostic": 0.8, "treatment": 0.82, "safety": 0.85, "monitoring": 0.8})
    coordinator_mutation: str | None = None  # None | "add_blocked:<text>" | "drop_protective" | "reword" | "fail"
    support_verdict: str = "supported"
    cite_evidence: bool = True
    failures: dict[str, list[str]] = field(default_factory=dict)  # role -> outcome per attempt, consumed in order
    chaos: float = 0.0  # Probability that any attempt fails with a random failure code.
    completion_tokens: dict[str, int] = field(default_factory=dict)
    latency: float = 0.0
    reconsult_changes: bool = False
    baseline_complexity: str = "intermediate"  # MDAgents triage answer.
    baseline_vote: str = "yes"  # MedAgents ballots.
    baseline_debate: bool = False  # Whether MDAgents experts ever write to each other.
    baseline_escalate: str = "no"  # TAO: whether tiers ask to escalate.
    baseline_accept: str = "yes"  # TAO: whether the higher tier accepts.
    self_check_plan: list[dict] | None = None  # B1-S+: the plan after the self-check. None repeats the draft.


def detect_role(messages: list[dict]) -> str:
    system = messages[0]["content"] if messages else ""
    user = messages[-1]["content"] if messages else ""
    if system.startswith("You check whether evidence supports"):
        return "support_check"
    if "Targeted re-consultation" in system:
        match = ROLE_LINE.search(user)
        return f"reconsult_{match.group(1) if match else 'unknown'}"
    if "This is the final release check" in system:
        return "safety_release"
    if "extract missing case facts" in system.lower():
        return "profiler"
    if len(messages) == 1 and system.startswith("You are an expert physician. Answer the task below."):
        return "single"
    match = ROLE_LINE.search(user)
    if match is None and ("Return JSON only" in user or "preparing the complete tumour-board recommendation" in system):
        return "baseline"
    return match.group(1) if match else "unknown"


class MockServer:
    def __init__(self, scenario: MockScenario | None = None, *, seed: int = 7, chars_per_token: float = 3.6, model_name: str = "mock-model"):
        self.scenario = scenario or MockScenario()
        self.rng = random.Random(seed)
        self.chars_per_token = chars_per_token
        self.model_name = model_name
        self.billed_tokens = 0
        self.requests: list[dict] = []
        self.calls_by_role: dict[str, int] = {}
        self._failure_queues = {role: list(codes) for role, codes in self.scenario.failures.items()}

    def _outcome(self, role: str) -> str:
        queue = self._failure_queues.get(role) or self._failure_queues.get(role.split("_")[0])
        if queue:
            return queue.pop(0)
        if self.scenario.chaos and self.rng.random() < self.scenario.chaos:
            return self.rng.choice(["429", "timeout", "parse", "truncate", "error"])
        return "ok"

    async def create(self, **kwargs) -> Any:
        messages = kwargs["messages"]
        role = detect_role(messages)
        self.requests.append({"role": role, "model": kwargs.get("model"), "messages": messages, "max_tokens": kwargs.get("max_tokens")})
        self.calls_by_role[role] = self.calls_by_role.get(role, 0) + 1
        if self.scenario.latency:
            await asyncio.sleep(self.scenario.latency)
        outcome = self._outcome(role)
        prompt_tokens = math.ceil(sum(len(m["content"]) for m in messages) / self.chars_per_token)
        if outcome == "429":
            raise MockRateLimit("rate limited")
        if outcome == "timeout":
            self.billed_tokens += prompt_tokens  # The server processed the prompt before the client gave up.
            raise asyncio.TimeoutError("mock timeout")
        if outcome == "error":
            raise MockServerError("mock 500")
        payload = self.respond(role, messages)
        content = json.dumps(payload, ensure_ascii=False)
        cap = kwargs.get("max_tokens")
        completion_tokens = self.scenario.completion_tokens.get(role) or math.ceil(len(content) / self.chars_per_token)
        finish = "stop"
        if outcome == "truncate" or (cap is not None and completion_tokens > cap):
            completion_tokens = cap or completion_tokens
            content = content[: max(1, len(content) // 2)]
            finish = "length"
        if outcome == "parse":
            content = "this is not json"
        self.billed_tokens += prompt_tokens + completion_tokens
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=prompt_tokens + completion_tokens),
        )

    # --- Role responders -------------------------------------------------------------------------------

    def _cite(self, messages: list[dict], n: int = 1) -> list[dict]:
        if not self.scenario.cite_evidence:
            return []
        ids = EVIDENCE_ID.findall(messages[-1]["content"])
        return [{"evidence_id": e} for e in ids[:n]]

    def _specialist(self, role: str, actions: list[dict], messages: list[dict], **extra) -> dict:
        cited = [dict(a, citations=a.get("citations", self._cite(messages)), rationale=a.get("rationale", "mock rationale")) for a in actions]
        return {
            "role": role, "summary": f"mock {role}", "structured_findings": [f"{role} finding"], "candidate_actions": cited,
            "risks_or_alerts": [], "confidence": self.scenario.confidence.get(role, 0.8), "supporting_facts": [], **extra,
        }

    def _plan_from_prompt(self, messages: list[dict]) -> list[dict]:
        text = messages[-1]["content"]
        start = text.find("{")
        try:
            payload, _ = json.JSONDecoder().raw_decode(text[start:])
        except (ValueError, json.JSONDecodeError):
            return []
        if "handoff" in payload:
            return payload["handoff"].get("plan", [])
        # Legacy full prompt (fixed pipeline): take every non-avoid specialist action.
        return [
            {**a, "owner_role": output.get("role", "treatment")}
            for output in payload.get("specialist_outputs", [])
            for a in output.get("candidate_actions", [])
            if a.get("stance") != "avoid"
        ]

    def _select(self, messages: list[dict]) -> dict:
        """The Coordinator picks handoff actions by ID; mutations change the content on purpose."""
        plan, mutation, new = self._plan_from_prompt(messages), self.scenario.coordinator_mutation or "", []
        if mutation.startswith("add_blocked:"):
            new.append({"action": mutation.split(":", 1)[1], "intent": "give", "priority": 1})
        elif mutation == "drop_protective":
            plan = [p for p in plan if p.get("intent") in {"give", "conditional"}]
        elif mutation == "reword" and plan:
            new.append({**plan.pop(0), "action_id": None})
            new[0]["action"] += " (as discussed)"
        return {
            "role": "coordinator", "summary": "mock synthesis", "final_answer": "Based on a comprehensive multidisciplinary evaluation, " + (plan[0]["action"] if plan else "no plan"),
            "selected_action_ids": [p["action_id"] for p in plan], "new_actions": new, "conflicts": [], "decision_rationale": "mock", "final_confidence": 0.86,
        }

    def respond(self, role: str, messages: list[dict]) -> dict:
        s = self.scenario
        if role == "treatment":
            plan = s.replacement_plan if (s.replacement_plan is not None and self.calls_by_role["treatment"] > 1) else s.treatment_plan
            return self._specialist("treatment", plan, messages, answer_candidate=plan[0]["action"] if plan else "")
        if role == "diagnostic":
            return self._specialist("diagnostic", s.diagnostic_actions, messages)
        if role == "monitoring":
            return self._specialist("monitoring", s.monitoring_actions, messages)
        if role == "safety":
            replaced = s.replacement_plan is not None and self.calls_by_role.get("treatment", 0) > 1
            blocks = s.safety_blocks_on_replacement if replaced else s.safety_blocks
            return self._specialist("safety", s.safety_actions, messages, safety_blocks=blocks, required_actions=s.safety_required)
        if role == "safety_release":
            return self._specialist("safety", [], messages, safety_blocks=s.release_blocks, required_actions=s.release_required)
        if role.startswith("reconsult_"):
            base = role.removeprefix("reconsult_")
            actions = s.treatment_plan if base == "treatment" else s.monitoring_actions if base == "monitoring" else s.diagnostic_actions
            return self._specialist(base, actions, messages)
        if role == "support_check":
            body = json.loads(messages[-1]["content"].split("\n", 1)[1])
            return {"judgements": {a: {e: s.support_verdict for e in item["evidence_ids"]} for a, item in body["actions"].items()}}
        if role == "profiler":
            return {"facts": []}
        if role == "single":
            plan = s.treatment_plan
            return {"final_answer": "Based on the case, " + "; ".join(a["action"] for a in plan)}
        if role == "baseline":  # evomdt.baselines: one reply that answers every step.
            checked = s.self_check_plan is not None and "Check your own plan once" in messages[-1]["content"]
            plan = [dict(a, rationale="mock", citations=self._cite(messages)) for a in (s.self_check_plan if checked else s.treatment_plan)]
            experts = [{"role": f"Specialist {i}", "expertise": "mock"} for i in range(1, 4)]
            speaks = s.baseline_debate and self.calls_by_role["baseline"] % 7 == 0
            return {
                "complexity": s.baseline_complexity, "experts": experts, "teams": [{"goal": f"Team {i}", "members": experts} for i in range(1, 4)],
                "vote": s.baseline_vote, "messages": [{"to": 1, "message": "mock"}, {"to": 2, "message": "mock"}] if speaks else [],
                **{k: f"mock {k}" for k in ("analysis", "report", "revisions", "answer", "request", "findings")},
                "required_expertise": [{"expertise_type": f"Specialist {i}", "tier": 1} for i in range(1, 3)], "risk_level": "medium",
                "escalate": s.baseline_escalate, "accept": s.baseline_accept, "recommendation": "mock", "message": "mock", "confidence": 0.8,
                "summary": "mock", "final_answer": "Mock recommendation", "final_plan": plan, "decision_rationale": "mock", "final_confidence": 0.8,
            }
        if role == "coordinator":
            if s.coordinator_mutation == "fail":
                return {"not": "a coordinator output"}  # Fails validation every attempt.
            if "selected_action_ids" in messages[0]["content"]:
                return self._select(messages)
            plan = [
                {"action": a["action"], "intent": a.get("intent"), "concepts": a.get("concepts", []), "condition": a.get("condition"),
                 "owner_role": a.get("owner_role", "treatment"), "priority": a.get("priority", 3), "rationale": "mock",
                 "citations": [{"evidence_id": e} for e in a.get("evidence_ids", [])]}
                for a in self._plan_from_prompt(messages)
            ]
            mutation = s.coordinator_mutation or ""
            if mutation.startswith("add_blocked:"):
                plan.append({"action": mutation.split(":", 1)[1], "intent": "give", "owner_role": "coordinator", "priority": 1, "rationale": "mock", "citations": []})
            elif mutation == "drop_protective":
                plan = [p for p in plan if p.get("intent") in {"give", "conditional"}]
            elif mutation == "reword" and plan:
                plan[0]["action"] = plan[0]["action"] + " (as discussed)"
            return {
                "role": "coordinator", "summary": "mock synthesis", "final_answer": "Based on a comprehensive multidisciplinary evaluation, " + (plan[0]["action"] if plan else "no plan"),
                "final_plan": plan, "conflicts": [], "decision_rationale": "mock", "audit_trace": ["mock coordinator"], "final_confidence": 0.86,
            }
        raise AssertionError(f"MockServer cannot answer role '{role}'")


class MockClient:
    def __init__(self, server: MockServer):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=server.create))


async def _no_sleep(_seconds: float) -> None:
    return None


def mock_provider_factory(server: MockServer, *, max_attempts: int = 3) -> Callable[[str], OpenAIChatProvider]:
    """Provider factory for EvoMDTSystem or AdaptiveEvoMDT: every model key maps to the mock server."""

    def factory(model_key: str) -> OpenAIChatProvider:
        config = LLMConfig(api_key="mock", base_url="http://mock", model_name=f"{server.model_name}:{model_key}", temperature=0.0, max_attempts=max_attempts)
        return OpenAIChatProvider(config, client=MockClient(server), sleep=_no_sleep)

    return factory
