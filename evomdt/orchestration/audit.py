"""A12: append-only, hash-chained audit log, and the plan hash that binds Safety verdicts to a plan.

A hash chain detects edits and deletions, but anyone can recompute a whole chain. Publish the final head
hash of each frozen run set so the published results can be checked against it.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel

GENESIS = "0" * 64


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_jsonable(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True)) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, float) and value != value:  # NaN is not valid JSON.
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _canonical_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def canonical_action(action: Any) -> dict[str, Any]:
    """The parts of an action that define what is done to the patient.

    Included: text, intent, concepts, condition and priority. Excluded: evidence IDs, owner role and IDs,
    because changing them does not change the treatment. Whitespace and case in the text are ignored.
    """
    data = action.model_dump(mode="json") if isinstance(action, BaseModel) else dict(action)
    return {
        "text": _canonical_text(str(data.get("text") or data.get("action") or "")),
        "intent": data.get("intent"),
        "concepts": sorted(set(data.get("concepts") or [])),
        "condition": _canonical_text(data["condition"]) if data.get("condition") else None,
        "priority": data.get("priority"),
    }


def plan_hash(actions: Iterable[Any]) -> str:
    """Stable over key order and action order, so a reordered plan keeps its Safety verdict (blueprint A12)."""
    canonical = sorted(json.dumps(canonical_action(action), sort_keys=True, ensure_ascii=False) for action in actions)
    return hashlib.sha256("\n".join(canonical).encode()).hexdigest()


class AuditLog:
    """Append-only and hash-chained: editing, reordering or removing an earlier event breaks ``verify``.

    With ``path`` set, every event is also appended to a JSONL file as it happens, so a crash mid-run
    still leaves a verifiable prefix.
    """

    GENESIS = GENESIS

    def __init__(self, path: str | Path | None = None, *, clock=time.time) -> None:
        self.events: list[dict[str, Any]] = []
        self.head = GENESIS
        self.path = Path(path) if path is not None else None
        self._clock = clock
        # Retrieval runs in worker threads and appends while the event loop does too. Without this lock two
        # appends can interleave in the file and race on the chain head.
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def append(self, kind: str, **payload: Any) -> dict[str, Any]:
        content = _jsonable(payload)
        with self._lock:
            body = {"seq": len(self.events), "kind": kind, "ts": round(self._clock(), 6), "payload": content, "prev": self.head}
            event = {**body, "hash": _digest(body)}
            self.events.append(event)
            self.head = event["hash"]
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def of_kind(self, kind: str) -> list[dict[str, Any]]:
        return [event for event in self.events if event["kind"] == kind]

    @staticmethod
    def verify_events(events: list[dict[str, Any]]) -> bool:
        prev = GENESIS
        for seq, event in enumerate(events):
            body = {key: event.get(key) for key in ("seq", "kind", "ts", "payload", "prev")}
            if event.get("prev") != prev or event.get("seq") != seq or event.get("hash") != _digest(body):
                return False
            prev = event["hash"]
        return True

    def verify(self) -> bool:
        return self.verify_events(self.events)

    @classmethod
    def load(cls, path: str | Path) -> list[dict[str, Any]]:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
