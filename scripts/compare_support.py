"""Lexical against LLM evidence verdicts on the pairs an LLM judged in stored live Adaptive-L runs. No API calls.

The LLM verdict is not a gold standard; people label that (annotation_sheets.py support-export). This shows only how
the free lexical check (the default since D36) differs from the LLM check it replaced, at several values of tau.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evomdt.config import AppConfig, RetrievalConfig  # noqa: E402
from evomdt.orchestration.audit import AuditLog  # noqa: E402
from evomdt.orchestration.evidence import SUPPORT_VALUE, EvidenceEngine, EvidenceLedger  # noqa: E402
from evomdt.orchestration.lexicon import Lexicon  # noqa: E402
from evomdt.orchestration.safety import normalize_action  # noqa: E402
from evomdt.retrieval import EvidenceSnippet, KnowledgeBase  # noqa: E402

TAUS = (0.55, 0.60, 0.65, 0.70)


def main() -> int:
    config = AppConfig.load(ROOT / "config.toml")
    kb = KnowledgeBase(RetrievalConfig(**{**config.retrieval.model_dump(), "kb_dir": str(ROOT / (config.evidence.kb_dir or config.retrieval.kb_dir))}))
    lexicon = Lexicon.load(ROOT / config.rules.lexicon_path)
    atoms = {a["evidence_id"]: a for a in map(json.loads, (ROOT / (config.evidence.kb_dir or config.retrieval.kb_dir) / "atoms.jsonl").open(encoding="utf-8"))}
    fields = {f.name for f in dataclasses.fields(EvidenceSnippet)}
    rows = []
    for path in sorted((ROOT / "artifacts" / "adaptive").glob("*/Adaptive-L/audit/*.jsonl")):
        for event in AuditLog.load(path):
            texts = event["payload"].get("actions", {}) if event["kind"] == "support_check" else {}
            for j in event["payload"].get("judgements", []) if texts else []:
                if j["method"] == "llm" and j["action_id"] in texts and j["evidence_id"] in atoms:
                    rows.append((f"{path.stem}:{j['action_id']}", texts[j["action_id"]], j["evidence_id"], j["verdict"]))
    texts = sorted({r[1] for r in rows})
    vectors = dict(zip(texts, kb.embedder.encode(texts))) if texts else {}
    kb.encode = vectors.__getitem__  # Each action text is encoded once, in one batch.
    engine = EvidenceEngine(kb, config.evidence, EvidenceLedger(), None, cancer=None, lexicon=lexicon)
    report = {"nature": "Stored live pairs; LLM verdicts are a comparison, not a gold standard.", "pairs": len(rows), "actions": len({r[0] for r in rows}), "by_tau": {}}
    for tau in TAUS:
        config.evidence.tau = tau
        table, best = Counter(), {}
        for key, text, evidence_id, llm in rows:
            snippet = EvidenceSnippet(**{**{k: v for k, v in atoms[evidence_id].items() if k in fields}, "score": 0.0})
            lexical = engine.lexical_support(normalize_action({"action": text}, lexicon, action_id="a"), snippet)
            table[f"llm_{llm}|lexical_{lexical}"] += 1
            pair = best.setdefault(key, [0.0, 0.0])
            best[key] = [max(pair[0], SUPPORT_VALUE[llm]), max(pair[1], SUPPORT_VALUE[lexical])]
        report["by_tau"][str(tau)] = {
            "exact_agreement": round(sum(v for k, v in table.items() if k.split("|")[0][4:] == k.split("|")[1][8:]) / max(1, len(rows)), 4),
            "table": dict(sorted(table.items())),
            "mean_action_support": {"llm": round(sum(b[0] for b in best.values()) / max(1, len(best)), 4), "lexical": round(sum(b[1] for b in best.values()) / max(1, len(best)), 4)},
            "actions_unsupported_by_llm_but_supported_by_lexical": sum(b[0] == 0 and b[1] == 1 for b in best.values()),
        }
    (ROOT / "results" / "adaptive" / "support_method_comparison.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
