"""A6: Safety-Reserved Budgeting (SRB), the paper's lead algorithm.

Each LLM task has a hard upper bound, ``cap = prompt_est + max_tokens``. At intake the ledger reserves the caps
of all mandatory tasks. An optional task may start only if what remains, minus the caps of optional tasks
already running, still covers that reserve. Resource limits can therefore delay or defer a mandatory task but
never cause it to be skipped silently: if the mandatory path cannot be funded the case is DEFERRED.

Departures from the blueprint listing (see docs/adaptive/04_deviations.md):
* Attempts are charged as they happen, failed ones included; a failed attempt's reservation is restored.
* A real prompt longer than its estimate resizes the reservation before dispatch, or defers the case.
* An overrun (actual > cap) is recorded and, if it breaks the invariant, defers the case instead of raising.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from .dag import Task, TaskDAG
from .resources import Deadline


class BudgetExhausted(RuntimeError):
    """The mandatory reserve can no longer be covered. The case must end DEFERRED."""


@dataclass
class BudgetLedger:
    remaining: int  # Tokens left for this case.
    reserved: dict[str, int] = field(default_factory=dict)  # Unfinished mandatory task -> cap.
    held: dict[str, int] = field(default_factory=dict)  # Running optional task -> cap.
    spent: int = 0
    events: list[dict] = field(default_factory=list)
    broken: bool = False
    # Tokens a running task has already charged in its current attempt. They come out of that task's own
    # envelope (its cap), so they are not counted twice, once as spent and again inside the reservation.
    inflight: dict[str, int] = field(default_factory=dict)

    def _open(self, book: dict[str, int]) -> int:
        return sum(max(0, cap - self.inflight.get(task_id, 0)) for task_id, cap in book.items())

    @property
    def reserve(self) -> int:
        """Funds still needed by unfinished mandatory tasks."""
        return self._open(self.reserved)

    def headroom(self) -> int:
        return self.remaining - self._open(self.held) - self.reserve

    def invariant_holds(self) -> bool:
        return self.headroom() >= 0

    def admit_case(self, mandatory: list[Task]) -> bool:
        """Intake check. False means the case is DEFERRED before any tokens are spent."""
        self.reserved = {t.id: t.cap for t in mandatory if t.cap}
        ok = self.remaining >= self.reserve
        self.events.append({"event": "admit" if ok else "defer", "reserve": self.reserve, "remaining": self.remaining})
        return ok

    def reserve_new(self, task: Task) -> bool:
        """A mandatory task added by a DAG patch must be fundable on top of the existing reserve."""
        if not task.mandatory or not task.cap:
            return True
        if self.headroom() - task.cap < 0:
            return False
        self.reserved[task.id] = task.cap
        return True

    def can_dispatch(self, task: Task) -> bool:
        if task.mandatory or not task.cap:
            return True  # A mandatory cap is already held inside the reserve.
        return self.remaining - self._open(self.held) - task.cap >= self.reserve

    def hold(self, task: Task) -> None:
        """Call at dispatch. Without this, two optional tasks in one tick could each pass can_dispatch and
        together dip into the reserve."""
        if not task.mandatory and task.cap:
            self.held[task.id] = task.cap

    def resize(self, task: Task, prompt_tokens_est: int) -> Task:
        """The real prompt is known at dispatch. Grow the reservation if it exceeds the estimate."""
        if prompt_tokens_est <= task.prompt_est:
            return task
        grown = Task(**{**task.__dict__, "prompt_est": prompt_tokens_est})
        delta = grown.cap - task.cap
        book = self.reserved if task.id in self.reserved else self.held if task.id in self.held else None
        self.events.append({"event": "resize", "task": task.id, "delta": delta})
        if book is not None:
            book[task.id] = grown.cap
        if not self.invariant_holds():
            if book is not None:
                book[task.id] = task.cap
            raise BudgetExhausted(f"{task.id}: prompt grew by {delta} tokens and the reserve can no longer be covered")
        return grown

    def charge_attempt(self, task: Task, tokens: int, status: str) -> None:
        """Charge one attempt. A successful attempt draws on the task's envelope. A failed attempt is charged in
        full and the envelope is restored for the retry; if the reserve can then no longer be covered, the
        task cannot retry (BudgetExhausted)."""
        self.remaining -= tokens
        self.spent += tokens
        self.events.append({"event": "charge", "task": task.id, "tokens": tokens, "status": status})
        if tokens > task.cap:
            self.events.append({"event": "overrun", "task": task.id, "tokens": tokens, "cap": task.cap})
        if status == "ok":
            self.inflight[task.id] = self.inflight.get(task.id, 0) + tokens
            if not self.invariant_holds():
                self.broken = True  # Only an overrun can do this; the scheduler defers if mandatory work remains.
            return
        self.inflight.pop(task.id, None)
        if not self.invariant_holds():
            if not task.mandatory:
                # The optional task cannot retry: release its hold now, not when the scheduler gets round to it,
                # so no other task ever sees its restored envelope eating into the reserve.
                self.release_optional(task)
                self.events.append({"event": "optional_refused_retry", "task": task.id})
                if self.invariant_holds():
                    raise BudgetExhausted(f"{task.id}: optional retry not affordable; abandoned")
            self.broken = True
            raise BudgetExhausted(f"{task.id}: retry no longer affordable after a failed attempt ({tokens} tokens)")

    def settle(self, task: Task) -> None:
        self.reserved.pop(task.id, None)
        self.held.pop(task.id, None)
        self.inflight.pop(task.id, None)
        if not self.invariant_holds():
            self.broken = True
        self.events.append({"event": "settle", "task": task.id, "remaining": self.remaining, "reserve": self.reserve})

    def release_optional(self, task: Task) -> None:
        self.held.pop(task.id, None)
        self.inflight.pop(task.id, None)


def next_tasks(tasks: dict[str, Task], done: set[str], running: set[str], abandoned: set[str], ledger: BudgetLedger,
               ranks: dict[str, float], slots_free: int) -> list[Task]:
    """Ready tasks, mandatory first, then longest critical path. An optional task the budget refuses is
    abandoned, so a task with a soft dependency on it proceeds instead of waiting (blueprint A6 listing)."""
    pending = [t for t in tasks.values() if t.id not in done and t.id not in running and t.id not in abandoned and not t.external]

    def hard_ready(t: Task) -> bool:
        return all(d in done for d in t.deps)

    for t in pending:
        if not t.mandatory and any(d in abandoned for d in t.deps):
            abandoned.add(t.id)  # Its hard input will never exist.
        elif not t.mandatory and hard_ready(t) and not ledger.can_dispatch(t):
            abandoned.add(t.id)

    def soft_ready(t: Task) -> bool:
        return all(s in done or s in abandoned or s not in tasks for s in t.soft_deps)

    ready = [t for t in pending if t.id not in abandoned and hard_ready(t) and soft_ready(t)]
    ready.sort(key=lambda t: (not t.mandatory, -ranks[t.id], t.id))
    batch: list[Task] = []
    for task in ready:
        if task.kind == "compute" or (len([b for b in batch if b.kind == "llm"]) < slots_free and ledger.can_dispatch(task)):
            ledger.hold(task)
            batch.append(task)
    return batch


Runner = Callable[[Task], Awaitable[object]]


@dataclass
class ScheduleResult:
    done: dict[str, object] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    abandoned: set[str] = field(default_factory=set)
    deferred_reason: str | None = None
    order: list[str] = field(default_factory=list)
    queue_seconds: dict[str, float] = field(default_factory=dict)

    @property
    def mandatory_complete(self) -> bool:
        return self.deferred_reason is None


class Scheduler:
    """Dispatch loop over a TaskDAG with SRB, a per-case concurrency limit and a deadline.

    The same Scheduler (and ledger) is reused across remediation rounds: completed tasks stay done, and tasks
    added by a DAG patch are picked up on the next ``run``.
    """

    def __init__(self, ledger: BudgetLedger, *, max_parallel: int, deadline: Deadline, on_event: Callable[[str, dict], None] | None = None):
        self.ledger = ledger
        self.max_parallel = max_parallel
        self.deadline = deadline
        self.on_event = on_event or (lambda kind, payload: None)
        self.result = ScheduleResult()
        self._ready_at: dict[str, float] = {}

    def _emit(self, kind: str, **payload) -> None:
        self.on_event(kind, payload)

    async def run(self, dag: TaskDAG, runner: Runner, *, stop_after: set[str] | None = None) -> ScheduleResult:
        """Run until every task is done, failed or abandoned, or until all tasks in ``stop_after`` are settled."""
        result = self.result
        if result.deferred_reason:
            return result
        ranks = dag.ranks()
        running: dict[asyncio.Task, Task] = {}
        done_ids = set(result.done)
        abandoned = result.abandoned

        def settled(task_id: str) -> bool:
            task = dag.tasks.get(task_id)
            external = task is not None and task.external
            return external or task_id in done_ids or task_id in abandoned or task_id in result.failed

        def finished() -> bool:
            if stop_after is not None and all(settled(t) for t in stop_after):
                return True
            return all(settled(t) for t in dag.tasks)

        try:
            while not finished():
                if self.deadline.expired:
                    raise asyncio.TimeoutError
                slots = self.max_parallel - sum(1 for t in running.values() if t.kind == "llm")
                now = time.monotonic()
                for t in dag.tasks.values():
                    if t.id not in self._ready_at and not settled(t.id) and all(d in done_ids for d in t.deps):
                        self._ready_at[t.id] = now  # Queue wait runs from here to dispatch.
                before = set(abandoned)
                batch = next_tasks(dag.tasks, done_ids | set(result.failed), {t.id for t in running.values()}, abandoned, self.ledger, ranks, slots)
                for task_id in abandoned - before:
                    self._emit("abandon", task=task_id, reason="budget refused optional task or its hard input is missing")
                for task in batch:
                    now = time.monotonic()
                    result.queue_seconds[task.id] = round(now - self._ready_at.get(task.id, now), 4)
                    self._emit("dispatch", task=task.id, mandatory=task.mandatory, cap=task.cap, headroom=self.ledger.headroom())
                    running[asyncio.ensure_future(runner(task))] = task
                if not running:
                    stuck = [t for t in dag.tasks.values() if not settled(t.id)]
                    mandatory = [t.id for t in stuck if t.mandatory]
                    if mandatory:
                        raise BudgetExhausted(f"mandatory task(s) cannot start: {mandatory}")
                    abandoned.update(t.id for t in stuck)
                    break
                finished_set, _ = await asyncio.wait(running, timeout=max(0.0, self.deadline.remaining), return_when=asyncio.FIRST_COMPLETED)
                if not finished_set:
                    raise asyncio.TimeoutError
                mandatory_failed = False
                for future in finished_set:
                    task = running.pop(future)
                    exc = future.exception()
                    if isinstance(exc, BudgetExhausted):
                        if task.mandatory:
                            raise exc
                        self.ledger.release_optional(task)
                        abandoned.add(task.id)
                        self._emit("abandon", task=task.id, reason=str(exc))
                        continue
                    self.ledger.settle(task)
                    if exc is not None:
                        result.failed[task.id] = f"{type(exc).__name__}: {str(exc)[:300]}"
                        self._emit("task_failed", task=task.id, mandatory=task.mandatory, error=result.failed[task.id])
                        if task.mandatory:
                            mandatory_failed = True  # The engine decides: fallback (Coordinator) or DEFERRED.
                        else:
                            abandoned.add(task.id)
                        continue
                    result.done[task.id] = future.result()
                    done_ids.add(task.id)
                    result.order.append(task.id)
                    self._emit("complete", task=task.id, remaining=self.ledger.remaining, reserve=self.ledger.reserve)
                    if self.ledger.broken and not self.ledger.invariant_holds():
                        unfinished = [t.id for t in dag.tasks.values() if t.mandatory and not settled(t.id)]
                        if unfinished:
                            raise BudgetExhausted(f"overrun broke the reserve with mandatory tasks unfinished: {unfinished}")
                if mandatory_failed:
                    break
        except BudgetExhausted as exc:
            result.deferred_reason = f"budget: {exc}"
        except asyncio.TimeoutError:
            unfinished = [t.id for t in dag.tasks.values() if t.mandatory and not settled(t.id)]
            result.deferred_reason = f"deadline expired with mandatory task(s) unfinished: {unfinished}" if unfinished else None
        finally:
            for future, task in running.items():
                future.cancel()
                # A cancelled call may already have been billed: charge its full cap, conservatively.
                if task.cap:
                    self.ledger.remaining -= task.cap
                    self.ledger.spent += task.cap
                    self.ledger.events.append({"event": "cancel_charge", "task": task.id, "tokens": task.cap})
                self.ledger.settle(task)
            if running:
                await asyncio.gather(*running, return_exceptions=True)
        if result.deferred_reason:
            self._emit("defer", reason=result.deferred_reason, remaining=self.ledger.remaining, reserve=self.ledger.reserve)
        return result
