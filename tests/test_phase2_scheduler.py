"""Phase 2: task DAG and Safety-Reserved Budgeting on synthetic runners (I2, I10). No network, no LLM."""
import asyncio
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evomdt.config import BudgetConfig
from evomdt.orchestration.dag import DAGError, Task, TaskDAG, build_plan_dag, compute_task, upward_ranks
from evomdt.orchestration.resources import Deadline
from evomdt.orchestration.scheduler import BudgetExhausted, BudgetLedger, Scheduler, next_tasks
from evomdt.orchestration.schemas import TeamDecision

SMALL = BudgetConfig(
    max_tokens={k: 100 for k in ("diagnostic", "treatment", "safety", "monitoring", "coordinator", "support_check", "safety_release")},
    prompt_est={k: 50 for k in ("diagnostic", "treatment", "safety", "monitoring", "coordinator", "support_check", "safety_release")},
)
FULL_TEAM = TeamDecision(selected=["diagnostic", "treatment", "safety", "monitoring", "coordinator"])
MANDATORY = {"treatment", "safety_review", "coordinator", "safety_release"}


class LLMFailure(RuntimeError):
    pass


def make_runner(ledger: BudgetLedger, rng: random.Random, fail_prob: float, max_attempts: int = 3):
    async def runner(task: Task):
        for _ in range(rng.randint(0, 3)):
            await asyncio.sleep(0)  # Random yields permute completion order.
        if task.kind == "compute":
            return task.id
        for attempt in range(1, max_attempts + 1):
            tokens = rng.randint(1, task.cap)
            ok = rng.random() >= fail_prob
            ledger.charge_attempt(task, tokens, "ok" if ok else "error")  # May raise BudgetExhausted.
            if ok:
                return task.id
        raise LLMFailure(f"{task.id} failed {max_attempts} attempts")

    return runner


def simulate(budget: int, seed: int, fail_prob: float = 0.0, team: TeamDecision = FULL_TEAM, max_parallel: int = 3):
    rng = random.Random(seed)
    dag = build_plan_dag(team, SMALL)
    ledger = BudgetLedger(remaining=budget)
    if not ledger.admit_case(dag.mandatory):
        return "DEFERRED", None, ledger, dag
    headroom_log: list[int] = []
    scheduler = Scheduler(ledger, max_parallel=max_parallel, deadline=Deadline(60),
                          on_event=lambda kind, p: headroom_log.append(ledger.headroom()) if kind == "complete" else None)
    result = asyncio.run(scheduler.run(dag, make_runner(ledger, rng, fail_prob)))
    if result.deferred_reason:
        status = "DEFERRED"
    elif MANDATORY & set(result.failed):
        status = "MANDATORY_FAILED"  # The engine maps this: Coordinator -> fallback HUMAN_REVIEW, others -> DEFERRED.
    else:
        status = "COMPLETE"
    failures = any(e["event"] == "charge" and e["status"] != "ok" for e in ledger.events)
    if not failures:
        # Proposition 1: with every call within its cap and no retries, the reserve is never breached.
        assert all(h >= 0 for h in headroom_log), "reserve breached while every call stayed within its cap"
    elif any(h < 0 for h in headroom_log):
        # A failed attempt may make a mandatory retry unaffordable. That must end DEFERRED, never a skip.
        assert status == "DEFERRED"
    return status, result, ledger, dag


def check_trace(status, result, dag):
    if status == "COMPLETE":
        assert MANDATORY <= set(result.done), "a mandatory task was skipped without DEFERRED"
        for task_id in set(dag.tasks) - set(result.done):
            assert not dag.tasks[task_id].mandatory and task_id in result.abandoned
    if status == "MANDATORY_FAILED":
        assert MANDATORY & set(result.failed)


def mandatory_reserve() -> int:
    return sum(t.cap for t in build_plan_dag(FULL_TEAM, SMALL).mandatory)


def test_reserve_is_the_sum_of_mandatory_caps():
    assert mandatory_reserve() == 4 * 150


def test_srb_reference_traces_5000():
    """I2 on 5,000 random traces: budget 0 to 2x the caps, random completion order and failed attempts."""
    caps = sum(t.cap for t in build_plan_dag(FULL_TEAM, SMALL).tasks.values())
    statuses = {"DEFERRED": 0, "COMPLETE": 0, "MANDATORY_FAILED": 0}
    rng = random.Random(7)
    for seed in range(5000):
        budget = rng.randint(0, 2 * caps)
        status, result, ledger, dag = simulate(budget, seed, fail_prob=rng.choice([0.0, 0.0, 0.2, 0.5]))
        statuses[status] += 1
        if result is not None:
            check_trace(status, result, dag)
        if budget < mandatory_reserve():
            assert status == "DEFERRED"
    assert all(count > 0 for count in statuses.values()), statuses


@settings(max_examples=200, deadline=None)
@given(budget=st.integers(min_value=0, max_value=2000), seed=st.integers(min_value=0, max_value=10**6),
       fail_prob=st.floats(min_value=0.0, max_value=0.9), parallel=st.integers(min_value=1, max_value=5))
def test_mandatory_tasks_complete_or_case_defers_property(budget, seed, fail_prob, parallel):
    status, result, _, dag = simulate(budget, seed, fail_prob, max_parallel=parallel)
    assert status in {"DEFERRED", "COMPLETE", "MANDATORY_FAILED"}  # I10: exactly one outcome.
    if result is not None:
        check_trace(status, result, dag)


def test_without_failures_an_admitted_case_always_completes_its_mandatory_path():
    """Proposition 1: if admitted and every call stays within its cap, every mandatory task is funded."""
    for seed in range(500):
        status, result, _, _ = simulate(mandatory_reserve() + random.Random(seed).randint(0, 600), seed)
        assert status == "COMPLETE" and MANDATORY <= set(result.done)


def test_two_optional_tasks_in_one_tick_cannot_breach_the_reserve():
    tasks = {
        "m": Task("m", "treatment", True, prompt_est=50, max_tokens=50),
        "o1": Task("o1", "diagnostic", False, prompt_est=50, max_tokens=50),
        "o2": Task("o2", "monitoring", False, prompt_est=50, max_tokens=50),
    }
    ledger = BudgetLedger(remaining=250)
    ledger.admit_case([tasks["m"]])
    batch = next_tasks(tasks, set(), set(), set(), ledger, upward_ranks(tasks), slots_free=3)
    assert [t.id for t in batch].count("m") == 1 and len([t for t in batch if not t.mandatory]) == 1
    assert ledger.invariant_holds()


def test_refused_optional_input_does_not_block_its_soft_dependent():
    budget = mandatory_reserve() + 10  # Not enough for Diagnostic (150) on top of the reserve.
    status, result, _, _ = simulate(budget, seed=3)
    assert status == "COMPLETE"
    assert "diagnostic" in result.abandoned and "treatment" in result.done


def test_failed_attempt_that_makes_the_retry_unaffordable_defers_the_case():
    dag = build_plan_dag(TeamDecision(selected=["treatment", "safety", "coordinator"]), SMALL)
    ledger = BudgetLedger(remaining=mandatory_reserve() + 20)
    assert ledger.admit_case(dag.mandatory)

    async def runner(task):
        if task.kind == "llm" and task.id == "treatment":
            ledger.charge_attempt(task, 140, "error")  # A charged failure; the reservation is restored.
        return task.id

    result = asyncio.run(Scheduler(ledger, max_parallel=3, deadline=Deadline(60)).run(dag, runner))
    assert result.deferred_reason and "treatment" not in result.done


def test_deadline_expiry_defers_and_charges_cancelled_calls():
    dag = build_plan_dag(TeamDecision(selected=["treatment", "safety", "coordinator"]), SMALL)
    ledger = BudgetLedger(remaining=10_000)
    ledger.admit_case(dag.mandatory)

    async def slow(task):
        if task.kind == "llm":
            await asyncio.sleep(5)
        return task.id

    result = asyncio.run(Scheduler(ledger, max_parallel=3, deadline=Deadline(0.05)).run(dag, slow))
    assert result.deferred_reason and "deadline" in result.deferred_reason
    assert any(e["event"] == "cancel_charge" for e in ledger.events)
    assert "safety_release" not in result.done


def test_prompt_longer_than_estimate_grows_the_reservation_or_defers():
    task = Task("t", "treatment", True, prompt_est=50, max_tokens=50)
    ledger = BudgetLedger(remaining=130)
    ledger.admit_case([task])
    grown = ledger.resize(task, 70)
    assert grown.cap == 120 and ledger.reserve == 120
    with pytest.raises(BudgetExhausted):
        ledger.resize(grown, 200)


def test_mandatory_failure_is_reported_not_hidden():
    dag = build_plan_dag(TeamDecision(selected=["treatment", "safety", "coordinator"]), SMALL)
    ledger = BudgetLedger(remaining=10_000)
    ledger.admit_case(dag.mandatory)

    async def runner(task):
        if task.id == "coordinator":
            raise LLMFailure("provider down")
        return task.id

    result = asyncio.run(Scheduler(ledger, max_parallel=3, deadline=Deadline(60)).run(dag, runner))
    assert "coordinator" in result.failed and "safety_release" not in result.done


def test_dag_is_add_only_and_keeps_mandatory_status():
    dag = build_plan_dag(FULL_TEAM, SMALL)
    with pytest.raises(DAGError):
        dag.add(Task("treatment", "treatment", False))
    with pytest.raises(DAGError):
        dag.add(Task("x", "treatment", True, deps=("diagnostic",)))  # mandatory on optional
    with pytest.raises(DAGError):
        dag.remove("monitoring")
    dag.add(Task("reconsult_monitoring", "monitoring", False, deps=("treatment",), round=2), reason="agreement remedy")
    assert dag.patches[-1]["reason"] == "agreement remedy"


def test_plan_aware_order_puts_safety_after_treatment_and_parallel_with_monitoring():
    dag = build_plan_dag(FULL_TEAM, SMALL)
    assert dag.tasks["safety_review"].deps == ("treatment",)
    assert dag.tasks["monitoring"].deps == ("treatment",)
    assert "diagnostic" in dag.tasks["treatment"].soft_deps
    blind = build_plan_dag(FULL_TEAM, SMALL, plan_aware=False)
    assert blind.tasks["safety_review"].deps == ("constraints",)


def test_ranks_put_mandatory_first_then_longest_path():
    tasks = {"a": Task("a", "x", False, est_seconds=500), "b": Task("b", "y", True, est_seconds=1)}
    ledger = BudgetLedger(remaining=10**6)
    ledger.admit_case([tasks["b"]])
    batch = next_tasks(tasks, set(), set(), set(), ledger, upward_ranks(tasks), slots_free=1)
    assert [t.id for t in batch] == ["b"]


def test_compute_tasks_spend_nothing():
    assert compute_task("gate", SMALL).cap == 0
    dag = TaskDAG()
    dag.add(compute_task("profile", SMALL))
    assert BudgetLedger(remaining=0).admit_case(dag.mandatory)
