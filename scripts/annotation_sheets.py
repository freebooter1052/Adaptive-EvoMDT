"""Human annotation for the two evidence parameters that need hand labels (blueprint A7, Phase 4 acceptance).

  tau-export      50 query/atom pairs from evidence needs of development and calibration cases (never test),
                  spread over the raw-cosine range, for a person to label relevant / partial / not_relevant
  tau-fit         choose tau from the labelled sheet: the raw-cosine cut that best separates relevant atoms
                  (maximum Youden J), reported with the label counts; prints the value to put in [evidence] tau
  support-export  a random sample of 50 support judgements from Adaptive-L audit logs for a hand check
  support-score   agreement between the hand check and the automatic judgements

Sheets contain guideline and dossier excerpts, so they are written to artifacts/adaptive/annotation/ (git-ignored).
Labels are made by people; this script never fills them in.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "artifacts" / "adaptive" / "annotation"
TAU_SHEET = OUT / "tau_pairs.csv"
SUPPORT_SHEET = OUT / "support_check.csv"
TAU_LABELS = {"relevant", "partial", "not_relevant"}
SUPPORT_LABELS = {"supported", "partial", "unsupported"}


def write(path: Path, rows: list[dict], extra: list[str]) -> None:
    if path.exists():
        with path.open(encoding="utf-8-sig") as handle:
            if any(any(r.get(c) for c in extra[:1]) for r in csv.DictReader(handle)):
                raise SystemExit(f"REFUSED: {path} already holds labels. Move it away to export a new sheet.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) + extra)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{c: "" for c in extra}})
    print(f"wrote {path} ({len(rows)} rows)")


def tau_export(args) -> int:
    from make_splits import assert_not_test, load_splits

    from evomdt.config import AppConfig, RetrievalConfig
    from evomdt.orchestration.lexicon import Lexicon
    from evomdt.orchestration.profiling import build_profile, load_red_flags
    from evomdt.retrieval import CANCER_TAGS, KnowledgeBase
    from run_adaptive_eval import load_cases

    config = AppConfig.load(ROOT / "config.toml")
    kb = KnowledgeBase(RetrievalConfig(**{**config.retrieval.model_dump(), "kb_dir": config.evidence.kb_dir or config.retrieval.kb_dir}))
    lexicon = Lexicon.load(config.rules.lexicon_path)
    flags = load_red_flags(config.rules.red_flags_path)
    splits = load_splits()
    cases = load_cases("development", None, None) + load_cases("calibration", None, None)
    assert_not_test([c.case_id for c in cases])
    rng = random.Random(args.seed)
    rng.shuffle(cases)
    candidates = []
    for case in cases[:40]:
        profile = build_profile(case, lexicon, flags)
        for need in profile.evidence_needs:
            hits = kb.search(need.query, top_k=6, cancer=CANCER_TAGS.get((case.cancer_type or "").lower()), source_types=set(need.source_types) or None)
            for rank, hit in enumerate(hits):
                candidates.append({"case_id": case.case_id, "need": need.description, "query": need.query, "source_type": hit.source_type,
                                   "evidence_id": hit.evidence_id, "rank": rank, "dense_cosine": hit.dense_cosine, "atom_text": hit.text[:700]})
    # Stratify over the cosine range so the cut can be located: 10 bins, 5 pairs each.
    cos = np.array([c["dense_cosine"] for c in candidates])
    edges = np.quantile(cos, np.linspace(0, 1, 11))
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        pool = [c for c in candidates if low <= c["dense_cosine"] <= high]
        rows += rng.sample(pool, min(5, len(pool)))
    for index, row in enumerate(rows):
        row["pair_id"] = f"tau{index:03d}"
    rng.shuffle(rows)  # Hide the cosine ordering from the labeller.
    rows = [{k: r[k] for k in ("pair_id", "case_id", "need", "query", "source_type", "evidence_id", "atom_text", "dense_cosine")} for r in rows]
    write(TAU_SHEET, rows, ["label", "labeller", "date", "comment"])
    print("Labels: relevant (the atom answers the need), partial, not_relevant. Hide the dense_cosine column while labelling.")
    return 0


def tau_fit(args) -> int:
    with TAU_SHEET.open(encoding="utf-8-sig") as handle:
        rows = [{**r, "label": (r.get("label") or "").strip().lower().replace(" ", "_")} for r in csv.DictReader(handle)]
    invalid = [r["pair_id"] for r in rows if r["label"] and r["label"] not in TAU_LABELS]
    if invalid:
        print(f"Unknown labels in {invalid}; use {sorted(TAU_LABELS)}.")
        return 1
    rows = [r for r in rows if r["label"]]
    if len(rows) < 30:
        print(f"Only {len(rows)} labelled pairs; label at least 30 (the blueprint asks for about 50).")
        return 1
    cos = np.array([float(r["dense_cosine"]) for r in rows])
    positive = np.array([r["label"] == "relevant" for r in rows])
    if positive.all() or not positive.any():
        print("tau needs both relevant and other pairs.")
        return 1
    best = None
    for cut in np.unique(cos):
        tpr = (positive & (cos >= cut)).sum() / max(1, positive.sum())
        fpr = (~positive & (cos >= cut)).sum() / max(1, (~positive).sum())
        if best is None or tpr - fpr > best[1]:
            best = (float(cut), float(tpr - fpr), float(tpr), float(fpr))
    report = {"labelled_pairs": len(rows), "relevant": int(positive.sum()), "tau": round(best[0], 4), "youden_j": round(best[1], 4),
              "sensitivity": round(best[2], 4), "false_positive_rate": round(best[3], 4),
              "labellers": sorted({r.get("labeller", "") for r in rows if r.get("labeller")})}
    path = ROOT / "results" / "adaptive" / "tau_fit.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    print(f"Set [evidence] tau = {report['tau']} in config.toml before the freeze.")
    return 0


def support_export(args) -> int:
    from evomdt.orchestration.audit import AuditLog

    folder = Path(args.runs)
    judgements = []
    for path in sorted(folder.glob("*.json")):
        outcome = json.loads(path.read_text(encoding="utf-8"))
        if outcome.get("kind") != "adaptive" or not outcome.get("audit_path") or not Path(outcome["audit_path"]).exists():
            continue
        events = AuditLog.load(outcome["audit_path"])
        for e in events:
            if e["kind"] == "support_check":
                texts = e["payload"].get("actions", {})
                for j in e["payload"]["judgements"]:
                    judgements.append({"case_id": outcome["case_id"], "action_id": j["action_id"], "action": texts.get(j["action_id"], ""),
                                       "evidence_id": j["evidence_id"], "method": j["method"], "automatic_verdict": j["verdict"]})
    if not judgements:
        print(f"No support judgements under {folder}; run Adaptive-L first.")
        return 1
    from evomdt.config import AppConfig, RetrievalConfig
    from evomdt.retrieval import KnowledgeBase

    config = AppConfig.load(ROOT / "config.toml")
    kb_dir = Path(config.evidence.kb_dir or config.retrieval.kb_dir)
    atoms = {json.loads(l)["evidence_id"]: json.loads(l)["text"] for l in (kb_dir / "atoms.jsonl").open(encoding="utf-8")}
    rng = random.Random(args.seed)
    sample = rng.sample(judgements, min(50, len(judgements)))
    rows = [{"check_id": f"sup{i:03d}", **{k: s[k] for k in ("case_id", "action_id", "action", "evidence_id", "method")}, "evidence_text": atoms.get(s["evidence_id"], "")[:900]}
            for i, s in enumerate(sample)]
    hidden = {r["check_id"]: s["automatic_verdict"] for r, s in zip(rows, sample)}
    (OUT / "support_check_key.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "support_check_key.json").write_text(json.dumps(hidden, indent=1), encoding="utf-8")
    write(SUPPORT_SHEET, rows, ["hand_verdict", "checker", "date", "comment"])
    print("The automatic verdicts are hidden in support_check_key.json so the hand check is blind.")
    return 0


def support_score(args) -> int:
    key = json.loads((OUT / "support_check_key.json").read_text(encoding="utf-8"))
    with SUPPORT_SHEET.open(encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if r.get("hand_verdict", "").strip() in SUPPORT_LABELS]
    if not rows:
        print("No hand verdicts yet.")
        return 1
    agree = sum(key[r["check_id"]] == r["hand_verdict"].strip() for r in rows)
    over = sum(key[r["check_id"]] == "supported" and r["hand_verdict"].strip() == "unsupported" for r in rows)
    report = {"checked": len(rows), "exact_agreement": round(agree / len(rows), 4), "automatic_supported_but_hand_unsupported": over}
    (ROOT / "results" / "adaptive" / "support_check_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["tau-export", "tau-fit", "support-export", "support-score"])
    parser.add_argument("--runs", default=str(ROOT / "artifacts" / "adaptive" / "runs" / "Adaptive-L"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return {"tau-export": tau_export, "tau-fit": tau_fit, "support-export": support_export, "support-score": support_score}[args.action](args)


if __name__ == "__main__":
    sys.exit(main())
