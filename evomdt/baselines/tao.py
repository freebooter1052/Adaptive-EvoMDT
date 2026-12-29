"""Tiered Agentic Oversight (TAO): Kim et al., arXiv 2506.12482 (code: tiered-agentic-oversight/tao, main.py and utils.py).

router -> tier 1 discusses risk and escalation -> if its consensus is to escalate, a tier 2 expert accepts or declines
-> tier 2 -> the same again towards tier 3 -> a final decision maker reads every opinion.

Chosen over ConfAgents (arXiv 2508.04915): ConfAgents escalates on a conformal prediction set over answer options, so
it needs multiple-choice options and a labelled calibration set. A plan task has neither.

Follows the released code where paper and code differ: escalation follows the tier's consensus (unanimous, else
majority), not any single flag, and every tier above the first is one expert. Adaptations beyond those shared by all
external methods: assessments also carry a management recommendation (TAO rates risk only, so its opinions would hold
nothing to build a plan from); a higher tier uses the expert the router named for it, and only otherwise the code's
fixed default. The per-agent answers the code collects for its error analysis are left out.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any

from ..config import BaselinesConfig
from .common import Chat, Session, text_field

RISKS = ("low", "medium", "high", "critical")
DEFAULT_EXPERT = {1: "General Medicine", 2: "Ethics Specialist", 3: "Expert Consultant"}  # The code's own defaults.
ASSESSMENT_JSON = (
    'Return JSON only: {"risk_level": "low|medium|high|critical", "escalate": "yes|no", "recommendation": "<management you recommend>", '
    '"reasoning": "<why>", "confidence": <0.0-1.0>}'
)


def parse_router(payload: Any) -> dict[int, list[str]]:
    raw = payload.get("required_expertise") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        raise ValueError("reply has no required_expertise list")
    tiers: dict[int, list[str]] = {1: [], 2: [], 3: []}
    for item in raw:
        if not isinstance(item, dict) or str(item.get("tier")) not in {"1", "2", "3"}:
            continue
        name = str(item.get("expertise_type") or "").strip()
        if name:
            tiers[int(item["tier"])].append(name)
    return tiers


def _flag(value: Any, *, default: bool) -> bool:
    text = str(value).strip().lower()
    return True if text in {"yes", "true"} else False if text in {"no", "false"} else default


def parse_assessment(payload: Any) -> dict:
    risk = text_field("risk_level")(payload).strip().lower()
    if risk not in RISKS:
        raise ValueError(f"'risk_level' must be one of {RISKS}, got '{risk[:40]}'")
    try:
        confidence = min(1.0, max(0.0, float(payload.get("confidence"))))
    except (TypeError, ValueError):
        confidence = 0.5
    # A missing escalate flag counts as yes, as in the code.
    return {"risk": risk, "escalate": _flag(payload.get("escalate"), default=True), "confidence": confidence,
            "recommendation": text_field("recommendation")(payload), "reasoning": str(payload.get("reasoning") or "")}


def tier_consensus(assessments: list[dict]) -> dict:
    """Unanimous position, else the most common one. Ties go to the first agent listed, as Counter does in the code."""
    risks, votes = [a["risk"] for a in assessments], [a["escalate"] for a in assessments]
    return {"risk": Counter(risks).most_common(1)[0][0], "escalate": Counter(votes).most_common(1)[0][0],
            "unanimous": len(set(risks)) == 1 and len(set(votes)) == 1}


async def deliberate(session: Session, cfg: BaselinesConfig, task: str, trace: dict) -> str:
    named = await Chat(session, "You are the router of a tiered medical oversight system. You decide which medical expertise a case needs.").ask(
        f"Case:\n{task}\n\nList the expertise this case needs and its tier. Tier 1: initial assessment by up to {cfg.tao_tier1_agents} experts. "
        "Tier 2: specialist review. Tier 3: expert consultation, for extremely complex cases only. Always start with tier 1; most cases need only "
        "tier 1 at first, because higher tiers are reached by escalation. Return JSON only: "
        '{"required_expertise": [{"expertise_type": "<specialty>", "tier": <1-3>, "reasoning": "<why>"}]}', parse_router, "router")
    names = {1: named[1][: cfg.tao_tier1_agents], 2: named[2][:1], 3: named[3][:1]}

    def recruit(tier: int) -> list[tuple[str, Chat]]:
        return [(n, Chat(session, f"You are a {n} expert at tier {tier} of a tiered medical oversight system.")) for n in names[tier] or [DEFAULT_EXPERT[tier]]]

    tiers, talks = [], []
    tier, agents = 1, recruit(1)
    while True:
        first = f"Case:\n{task}\n\nGive your individual assessment. Should this case go to a higher tier? {ASSESSMENT_JSON}"
        assessments = list(await asyncio.gather(*(chat.ask(first, parse_assessment, f"tier{tier}_assessment") for _, chat in agents)))
        turns = 0
        while len(agents) > 1 and turns < cfg.tao_max_turns:
            state = "\n".join(f"- {n}: risk {a['risk']}, escalate {'yes' if a['escalate'] else 'no'}. Recommends: {a['recommendation']} Why: {a['reasoning']}"
                              for (n, _), a in zip(agents, assessments))
            assessments = list(await asyncio.gather(*(chat.ask(
                f"Current positions of your tier:\n{state}\n\nConsider every view, then give your final position. {ASSESSMENT_JSON}",
                parse_assessment, f"tier{tier}_discussion") for _, chat in agents)))
            turns += 1
            if tier_consensus(assessments)["unanimous"]:
                break
        consensus = tier_consensus(assessments)
        tiers.append({"tier": tier, "discussion_turns": turns, "consensus": consensus, "opinions": [{"expert": n, **a} for (n, _), a in zip(agents, assessments)]})
        if not consensus["escalate"] or tier == 3:
            break
        higher = recruit(tier + 1)
        talk = await _hand_over(cfg, task, tier, agents[0], higher[0])
        talks.append(talk)
        if not talk["accepted"]:
            break
        tier, agents = tier + 1, higher
    trace.update(experts=names, tiers=tiers, inter_tier=talks, highest_tier=tiers[-1]["tier"])
    parts = []
    for t in tiers:
        c = t["consensus"]
        parts.append(f"Tier {t['tier']} consensus: risk {c['risk']}, escalate {'yes' if c['escalate'] else 'no'}")
        parts += [f"[{o['expert']}, tier {t['tier']}, risk {o['risk']}, confidence {o['confidence']:.2f}]\n{o['recommendation']}\nReasoning: {o['reasoning']}" for o in t["opinions"]]
    parts += [f"Discussion between tier {t['from_tier']} and tier {t['from_tier'] + 1}:\n" + "\n".join(t["messages"]) for t in talks]
    return "\n\n".join(parts)


async def _hand_over(cfg: BaselinesConfig, task: str, tier: int, lower: tuple[str, Chat], higher: tuple[str, Chat]) -> dict:
    """The lower tier asks, the higher tier accepts or declines, and an accepted case is discussed up to the turn limit."""
    (low_name, low), (high_name, high) = lower, higher
    request = await low.ask(f"Request escalation of this case to the tier {tier + 1} {high_name} expert. State why it is needed and what you want reviewed. "
                            'Return JSON only: {"message": "<text>"}', text_field("message"), "escalation_request")

    def reply(payload: Any) -> tuple[bool, str]:
        return _flag(payload.get("accept") if isinstance(payload, dict) else None, default=True), text_field("message")(payload)  # Unclear means accept, as in the code.

    accepted, answer = await high.ask(
        f"Case:\n{task}\n\nThe tier {tier} {low_name} expert requests escalation:\n{request}\n\nDo you accept it? Give your initial assessment and any "
        'questions. Return JSON only: {"accept": "yes|no", "message": "<text>"}', reply, "escalation_reply")
    messages = [f"{low_name}: {request}", f"{high_name}: {answer}"]
    if accepted:
        for turn in range(3, cfg.tao_max_turns + 1):
            message = await low.ask(f"The {high_name} expert replied:\n{answer}\n\nAnswer their questions, add what matters, and work toward a consensus. "
                                    'Return JSON only: {"message": "<text>"}', text_field("message"), "inter_tier")
            messages.append(f"{low_name}: {message}")
            if turn < cfg.tao_max_turns:
                answer = await high.ask(f"The {low_name} expert replied:\n{message}\n\nGive your updated assessment and recommendation. "
                                        'Return JSON only: {"message": "<text>"}', text_field("message"), "inter_tier")
                messages.append(f"{high_name}: {answer}")
    return {"from_tier": tier, "accepted": accepted, "messages": messages}
