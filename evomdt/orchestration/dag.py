"""A4: task DAG with HEFT upward rank, soft dependencies and add-only patching (finding F1, gap G2).

Hard dependencies must complete first. A soft dependency is an optional input: wait while it can still run,
proceed if it was refused or failed, so no task waits forever on an optional task the budget refused.
Patching only adds tasks; it can never remove a task or make a mandatory task optional (the risk ratchet).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

from ..config import BudgetConfig
from .schemas import TeamDecision


@dataclass(frozen=True)
class Task:
    id: str
    role: str
    mandatory: bool
    kind: str = "llm"  # "llm" spends tokens; "compute" runs locally and spends none.
    deps: tuple[str, ...] = ()  # Hard: the task cannot start without these.
    soft_deps: tuple[str, ...] = ()  # Optional inputs: wait if they can run, proceed if refused.
    est_seconds: float = 60.0
    prompt_est: int = 3000  # Estimated prompt tokens; raised at dispatch if the real prompt is longer.
    max_tokens: int = 5000  # Hard completion cap, passed to the LLM call.
    round: int = 1
    reason: str = ""
    external: bool = False  # Run inline by the engine (remediation), recorded in the DAG; the scheduler skips it.

    @property
    def cap(self) -> int:
        return 0 if self.kind == "compute" else self.prompt_est + self.max_tokens


def upward_ranks(tasks: dict[str, Task]) -> dict[str, float]:
    """HEFT upward rank: a task's own time plus the longest path below it."""
    children: dict[str, list[str]] = {t: [] for t in tasks}
    for task in tasks.values():
        for dep in (*task.deps, *task.soft_deps):
            if dep in children:
                children[dep].append(task.id)

    @lru_cache(maxsize=None)
    def rank(task_id: str) -> float:
        below = max((rank(c) for c in children[task_id]), default=0.0)
        return tasks[task_id].est_seconds + below

    return {t: rank(t) for t in tasks}


class DAGError(ValueError):
    pass


@dataclass
class TaskDAG:
    tasks: dict[str, Task] = field(default_factory=dict)
    patches: list[dict] = field(default_factory=list)

    def add(self, task: Task, reason: str = "") -> None:
        """Add-only. Re-adding an existing ID may only keep or raise its mandatory status."""
        existing = self.tasks.get(task.id)
        if existing is not None:
            if existing.mandatory and not task.mandatory:
                raise DAGError(f"cannot make mandatory task '{task.id}' optional")
            task = replace(existing, mandatory=existing.mandatory or task.mandatory)
        for dep in task.deps:
            if dep not in self.tasks and dep != task.id:
                raise DAGError(f"task '{task.id}' hard-depends on unknown task '{dep}'")
            if task.mandatory and dep in self.tasks and not self.tasks[dep].mandatory:
                raise DAGError(f"mandatory task '{task.id}' may not hard-depend on optional task '{dep}'")
        self.tasks[task.id] = task
        self._check_acyclic()
        if reason:
            self.patches.append({"task": task.id, "reason": reason, "mandatory": task.mandatory})

    def remove(self, task_id: str) -> None:  # pragma: no cover - documents the invariant
        raise DAGError("tasks are never removed from the DAG (blueprint 3.2, risk ratchet)")

    def _check_acyclic(self) -> None:
        state: dict[str, int] = {}

        def visit(node: str) -> None:
            if state.get(node) == 1:
                raise DAGError(f"cycle through '{node}'")
            if state.get(node) == 2 or node not in self.tasks:
                return
            state[node] = 1
            for dep in (*self.tasks[node].deps, *self.tasks[node].soft_deps):
                visit(dep)
            state[node] = 2

        for node in self.tasks:
            visit(node)

    @property
    def mandatory(self) -> list[Task]:
        return [t for t in self.tasks.values() if t.mandatory]

    def ranks(self) -> dict[str, float]:
        return upward_ranks(self.tasks)

    def describe(self) -> list[dict]:
        ranks = self.ranks()
        return [
            {"id": t.id, "role": t.role, "kind": t.kind, "mandatory": t.mandatory, "deps": list(t.deps),
             "soft_deps": list(t.soft_deps), "cap": t.cap, "rank": round(ranks[t.id], 2), "round": t.round}
            for t in self.tasks.values()
        ]


def llm_task(task_id: str, role: str, cap_key: str, budget: BudgetConfig, *, mandatory: bool, deps=(), soft_deps=(), round_no: int = 1, reason: str = "") -> Task:
    return Task(
        id=task_id,
        role=role,
        mandatory=mandatory,
        deps=tuple(deps),
        soft_deps=tuple(soft_deps),
        est_seconds=budget.est_seconds.get(role, 120.0),
        prompt_est=budget.prompt_est.get(cap_key, 10000),
        max_tokens=budget.max_tokens.get(cap_key, 6000),
        round=round_no,
        reason=reason,
    )


def compute_task(task_id: str, budget: BudgetConfig, *, deps=(), soft_deps=(), mandatory: bool = True) -> Task:
    return Task(id=task_id, role=task_id, mandatory=mandatory, kind="compute", deps=tuple(deps), soft_deps=tuple(soft_deps),
                est_seconds=budget.est_seconds.get(task_id, 1.0), prompt_est=0, max_tokens=0)


def build_plan_dag(team: TeamDecision, budget: BudgetConfig, *, plan_aware: bool = True, support_check_llm: bool = True, handoff: str = "compact",
                   safety_sees_team: bool = False) -> TaskDAG:
    """Template for oncology plan tasks (blueprint Figure 4), restricted to the selected team.

    Treatment, Safety review, Coordinator and the release review are mandatory. Diagnostic and Monitoring are
    optional when selected; Diagnostic is a soft input to Treatment. With ``plan_aware`` off (an ablation), Safety
    and Monitoring run beside Treatment, as in the baseline. With ``safety_sees_team`` the Safety review waits for
    Diagnostic and Monitoring (soft: it proceeds if they were refused or failed), so that it can review every action
    the Coordinator may merge. That is what makes skipping the release review possible.
    """
    dag = TaskDAG()
    dag.add(compute_task("profile", budget))
    dag.add(compute_task("retrieve", budget, deps=("profile",)))
    dag.add(compute_task("constraints", budget, deps=("profile", "retrieve")))
    soft_for_gate: list[str] = []
    treatment_soft: list[str] = []
    if "diagnostic" in team.selected:
        dag.add(llm_task("diagnostic", "diagnostic", "diagnostic", budget, mandatory=False, deps=("retrieve",)))
        treatment_soft.append("diagnostic")
        soft_for_gate.append("diagnostic")
    dag.add(llm_task("treatment", "treatment", "treatment", budget, mandatory=True, deps=("constraints",), soft_deps=treatment_soft))
    upstream = ("treatment",) if plan_aware else ("constraints",)
    if "monitoring" in team.selected:
        dag.add(llm_task("monitoring", "monitoring", "monitoring", budget, mandatory=False, deps=upstream))
        soft_for_gate.append("monitoring")
    team_first = tuple(r for r in ("diagnostic", "monitoring") if r in team.selected) if safety_sees_team and plan_aware else ()
    dag.add(llm_task("safety_review", "safety", "safety", budget, mandatory=True, deps=upstream, soft_deps=team_first))
    gate_deps = ("treatment", "safety_review")
    if support_check_llm:
        dag.add(llm_task("support_check", "support_check", "support_check", budget, mandatory=False, deps=("treatment",)))
        soft_for_gate.append("support_check")
    dag.add(compute_task("gate", budget, deps=gate_deps, soft_deps=tuple(soft_for_gate)))
    coordinator_key = "coordinator" if handoff == "compact" else "coordinator_full"
    dag.add(llm_task("coordinator", "coordinator", coordinator_key, budget, mandatory=True, deps=("gate",)))
    dag.add(llm_task("safety_release", "safety", "safety_release", budget, mandatory=True, deps=("coordinator",)))
    dag.add(compute_task("release", budget, deps=("safety_release",)))
    return dag
