"""MDAgents: Kim et al., NeurIPS 2024 (mitmedialab/MDAgents). Complexity check -> one clinician | an MDT that debates |
several teams reporting to a decision maker. Re-implementation; adaptations in ``evomdt/baselines/__init__.py``."""
from __future__ import annotations

import asyncio
from typing import Any

from ..config import BaselinesConfig
from .common import Chat, Session, choice_field, parse_experts, text_field


def parse_teams(payload: Any, teams: int, members: int) -> list[dict]:
    raw = payload.get("teams") if isinstance(payload, dict) else None
    out = []
    for item in raw or []:
        if isinstance(item, dict):
            out.append({"goal": str(item.get("goal") or "clinical assessment"), "members": parse_experts({"experts": item.get("members")}, members)})
    if not out:
        raise ValueError("reply names no teams")
    return out[:teams]


def parse_messages(payload: Any, speaker: int, count: int) -> list[tuple[int, str]]:
    """Messages one expert sends in a debate turn. An empty list means the expert has nothing to add."""
    raw = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        raise ValueError("reply has no messages list")
    out = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("message") or "").strip():
            continue
        try:
            target = int(item.get("to"))
        except (TypeError, ValueError):
            continue
        if 1 <= target <= count and target != speaker:
            out.append((target, str(item["message"]).strip()))
    return out


async def deliberate(session: Session, cfg: BaselinesConfig, task: str, trace: dict) -> str | None:
    triage = Chat(session, "You are a medical expert who makes the initial assessment and decides how complex a medical query is.")
    level = await triage.ask(
        f"Case:\n{task}\n\nHow complex is this case? basic: one clinician can answer it. intermediate: several experts should discuss it. "
        'advanced: several teams from different departments must work together. Return JSON only: {"complexity": "basic|intermediate|advanced"}',
        choice_field("complexity", ("basic", "intermediate", "advanced")), "complexity")
    trace["complexity"] = level
    if level == "basic":
        return None  # One clinician answers: the decision step alone.
    return await (_debate(session, cfg, task, trace) if level == "intermediate" else _run_teams(session, cfg, task, trace))


async def _debate(session: Session, cfg: BaselinesConfig, task: str, trace: dict) -> str:
    experts = await Chat(session, "You are an experienced clinician who recruits experts with different backgrounds for a case discussion.").ask(
        f"Case:\n{task}\n\nRecruit {cfg.mdagents_experts} experts with different specialties. Return JSON only: "
        '{"experts": [{"role": "<specialty>", "expertise": "<what they do>"}]}', lambda p: parse_experts(p, cfg.mdagents_experts), "recruit")
    roster = "\n".join(f"{i}. {e['role']} - {e['expertise']}" for i, e in enumerate(experts, 1))
    chats = [Chat(session, f"You are a {e['role']}. {e['expertise']} You work with other medical experts in a team.") for e in experts]

    async def answer(chat: Chat, prompt: str, step: str) -> str:
        return await chat.ask(f'{prompt} Return JSON only: {{"answer": "<your recommendation>"}}', text_field("answer"), step)

    opinions = list(await asyncio.gather(*(answer(c, f"Case:\n{task}\n\nGive your management recommendation.", "opinion") for c in chats)))
    log = []
    for round_no in range(1, cfg.mdagents_rounds + 1):
        inbox = {i: "\n".join(f"Expert {j} ({experts[j - 1]['role']}): {o}" for j, o in enumerate(opinions, 1) if j != i) for i in range(1, len(chats) + 1)}
        sent_in_round = 0
        for turn in range(1, cfg.mdagents_turns + 1):
            # The reference code asks three questions here (speak? to whom? what?); this is the same choice in one call.
            sent = await asyncio.gather(*(
                chat.ask(f"Messages from your team:\n{inbox[i] or '(none)'}\n\nTeam:\n{roster}\n\nYou are expert {i}. If you want to convince a "
                         'colleague of something, write to them with a short reason; otherwise send nothing. Return JSON only: '
                         '{"messages": [{"to": <expert number>, "message": "<text>"}]}', lambda p, i=i: parse_messages(p, i, len(chats)), "debate")
                for i, chat in enumerate(chats, 1)))
            posts = [(i, to, text) for i, items in enumerate(sent, 1) for to, text in items]
            if not posts:
                break
            sent_in_round += len(posts)
            log += [{"round": round_no, "turn": turn, "from": i, "to": to, "message": text} for i, to, text in posts]
            inbox = {k: "\n".join(f"Expert {i} ({experts[i - 1]['role']}): {text}" for i, to, text in posts if to == k) for k in inbox}
        if not sent_in_round:
            break
        opinions = list(await asyncio.gather(*(answer(c, "After this discussion, give your final management recommendation for the case.", "final_opinion") for c in chats)))
    trace.update(experts=experts, debate=log, opinions=opinions)
    return "\n\n".join(f"[{e['role']}]\n{o}" for e, o in zip(experts, opinions))


async def _run_teams(session: Session, cfg: BaselinesConfig, task: str, trace: dict) -> str:
    teams = await Chat(session, "You are an experienced clinician who organizes multidisciplinary teams for complex cases.").ask(
        f"Case:\n{task}\n\nOrganize {cfg.mdagents_teams} teams of {cfg.mdagents_team_size} clinicians. The first is the initial assessment team "
        "and the last is the final review and decision team. List each team's lead first. Return JSON only: "
        '{"teams": [{"goal": "<team name and purpose>", "members": [{"role": "<specialty>", "expertise": "<what they do>"}]}]}',
        lambda p: parse_teams(p, cfg.mdagents_teams, cfg.mdagents_team_size), "recruit_teams")

    async def work(team: dict, earlier: str) -> str:
        lead, *assistants = team["members"]
        chat = Chat(session, f"You are a {lead['role']}. {lead['expertise']} You lead a medical team. Its goal: {team['goal']}.")
        context = f"Case:\n{task}" + (f"\n\nReports from earlier teams:\n{earlier}" if earlier else "")
        findings = ""
        if assistants:
            names = ", ".join(a["role"] for a in assistants)
            request = await chat.ask(f"{context}\n\nYour assistants: {names}. State briefly what each should investigate. "
                                     'Return JSON only: {"request": "<text>"}', text_field("request"), "delegate")
            results = await asyncio.gather(*(
                Chat(session, f"You are a {a['role']}. {a['expertise']} You assist a medical team. Its goal: {team['goal']}.").ask(
                    f'{context}\n\nYour lead asks:\n{request}\n\nReturn your findings. Return JSON only: {{"findings": "<text>"}}', text_field("findings"), "investigate")
                for a in assistants))
            findings = "\n\n".join(f"[{a['role']}]\n{r}" for a, r in zip(assistants, results))
        prompt = f"Findings from your assistants:\n{findings}" if findings else context
        return await chat.ask(f'{prompt}\n\nWrite your team\'s report with a management recommendation. Return JSON only: {{"report": "<text>"}}', text_field("report"), "team_report")

    reports: list[str] = []
    for team in teams:  # In order: each team reads the reports written before it.
        reports.append(await work(team, "\n\n".join(reports)))
    trace.update(teams=teams)
    return "\n\n".join(f"[{t['goal']}]\n{r}" for t, r in zip(teams, reports))
