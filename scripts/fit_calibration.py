"""Fit the gate's calibrated-confidence model and pick risk-adaptive thresholds on the CALIBRATION split only.

Label: "acceptable" = LLM-judge score above 5 (0-10 scale, against the case report's plan). The judge is an LLM,
so this is a proxy label, never a physician assessment. Features: lowest specialist confidence, confidence
spread, and agreement. Agreement follows the pre-registered gate definition (config gate.agreement_method,
text matching per blueprint Appendix A since 2026-11-08); the A9 concept version is reported as a diagnostic.
Coordinator confidence is excluded (blueprint A9).

Sources:
  --source archived   B3-L runs in artifacts/paper_eval/runs/evomdt (features from baseline outputs). This is a
                      PROVISIONAL fit: adaptive outputs (plan-aware Safety) have a different feature distribution,
                      so refit with --source adaptive once Adaptive-L has run on the calibration split.
  --source adaptive   gate signals from adaptive outcome files (first gate report of each run).

Any held-out test case in the input stops the script. Outputs a Calibrator JSON and a report with cross-fitted
AUROC (5 folds x 20 repeats), a bootstrap interval, ECE, and Learn-then-Test threshold paths per risk target.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_splits import assert_not_test, load_splits  # noqa: E402

from evomdt.models import AgentOutput  # noqa: E402
from evomdt.orchestration.calibration import FEATURES, expected_calibration_error, fit_calibrator, select_threshold  # noqa: E402
from evomdt.orchestration.gate import action_agreement, specialist_signals, text_agreement  # noqa: E402
from evomdt.orchestration.lexicon import Lexicon  # noqa: E402
from evomdt.orchestration.safety import normalize_actions  # noqa: E402

METHOD = "text"  # Overwritten from config.toml in main().
JUDGE = ROOT / "artifacts" / "paper_eval" / "judge" / "minimaxai_minimax_m3_1_flash" / "evomdt"
RUNS = ROOT / "artifacts" / "paper_eval" / "runs" / "evomdt"


def archived_rows(case_ids: list[str], lexicon: Lexicon) -> tuple[list[dict], list[int], list[str]]:
    rows, labels, used = [], [], []
    for case_id in case_ids:
        judge, run = JUDGE / f"{case_id}.json", RUNS / f"{case_id}.json"
        if not judge.exists() or not run.exists():
            continue
        payload = json.loads(run.read_text(encoding="utf-8"))
        outputs = {t["role"]: AgentOutput.model_validate(t["parsed_output"]) for t in payload["agent_traces"] if t["role"] != "coordinator"}
        actions = {r: normalize_actions(o.candidate_actions, lexicon, prefix=f"{r[0]}_", owner_role=r) for r, o in outputs.items()}
        avoid = {r: {c for a in acts if a.intent == "avoid" for c in lexicon.match(a.text).excluded} for r, acts in actions.items() if r != "treatment"}
        concept, _, _ = action_agreement(actions.get("treatment", []), {r: a for r, a in actions.items() if r != "treatment"}, avoid)
        text = text_agreement(outputs)
        signals = specialist_signals(outputs, text if METHOD == "text" else concept)
        signals["agreement_concept_a9"] = concept
        coordinator = next((t for t in payload["agent_traces"] if t["role"] == "coordinator"), None)
        signals["coordinator_confidence"] = coordinator["parsed_output"]["final_confidence"] if coordinator else float("nan")
        rows.append(signals)
        labels.append(int(json.loads(judge.read_text(encoding="utf-8"))["score"] > 5))
        used.append(case_id)
    return rows, labels, used


def adaptive_rows(outcome_dir: Path, case_ids: set[str], condition: str) -> tuple[list[dict], list[int], list[str]]:
    """Gate signals from the FIRST gate report of each adaptive run (written by run_adaptive_eval.py), labelled
    by the judge files written by ``score_paper_eval.py judge-arm --condition <condition>``."""
    rows, labels, used = [], [], []
    for path in sorted(outcome_dir.glob("*.json")):
        outcome = json.loads(path.read_text(encoding="utf-8"))
        if outcome.get("kind") != "adaptive" or outcome.get("mutant"):
            continue
        judge = JUDGE.parent / condition / f"{outcome['case_id']}.json"
        if outcome["case_id"] not in case_ids or not outcome.get("gate_reports") or not judge.exists():
            continue
        signals = outcome["gate_reports"][0]["signals"]
        rows.append({k: signals[k] for k in FEATURES})
        labels.append(int(json.loads(judge.read_text(encoding="utf-8"))["score"] > 5))
        used.append(outcome["case_id"])
    return rows, labels, used


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def coordinator_auroc(rows: list[dict], y: np.ndarray) -> dict | None:
    """Coordinator self-reported confidence, over runs that have one (fallback runs have none)."""
    pairs = [(r["coordinator_confidence"], label) for r, label in zip(rows, y) if not np.isnan(r.get("coordinator_confidence", np.nan))]
    if len(pairs) < 10:
        return None
    scores, labels = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    return {"auroc": round(auroc(scores, labels), 4), "n": len(pairs)}


def appendix_a_diagnostic(rows: list[dict], labels: list[int]) -> dict:
    """Same three-signal model with the A9 concept agreement in place of the pre-registered text agreement."""
    swapped = [{**r, "agreement": r["agreement_concept_a9"]} for r in rows]
    y = np.array(labels)
    return {
        "auroc_concept_agreement_only": round(auroc(np.array([r["agreement"] for r in swapped]), y), 4),
        "auroc_crossfitted_three_signal_concept_agreement": round(auroc(crossfit(swapped, labels), y), 4),
        "note": "Diagnostic only. The gate uses text agreement (pre-registration decision of 2026-11-08).",
    }


def contribution_claim(diffs: list[float]) -> dict:
    """The calibrated confidence may be called an improvement only if it beats the simplest alternative, the lowest
    specialist confidence, with the whole 95% interval above zero. Otherwise it is an implementation detail."""
    low = float(np.percentile(diffs, 2.5)) if diffs else float("nan")
    supported = low > 0
    return {"supported": supported, "statement": (
        "The calibrated model separates acceptable from unacceptable plans better than the lowest specialist confidence alone."
        if supported else
        "No evidence that the calibrated model beats the lowest specialist confidence alone. Do not claim it as a contribution.")}


def crossfit(rows: list[dict], labels: list[int], seed: int = 7, folds: int = 5, repeats: int = 20) -> np.ndarray:
    y = np.array(labels)
    rng = np.random.default_rng(seed)
    predictions = np.zeros((repeats, len(rows)))
    for r in range(repeats):
        order = rng.permutation(len(rows))
        # Stratified folds: deal positives and negatives round-robin.
        fold_of = np.empty(len(rows), dtype=int)
        for cls in (0, 1):
            members = [i for i in order if y[i] == cls]
            for k, i in enumerate(members):
                fold_of[i] = k % folds
        for f in range(folds):
            train = [i for i in range(len(rows)) if fold_of[i] != f]
            model = fit_calibrator([rows[i] for i in train], [labels[i] for i in train])
            for i in range(len(rows)):
                if fold_of[i] == f:
                    predictions[r, i] = model.predict(rows[i])
    return predictions.mean(axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["archived", "adaptive"], default="archived")
    parser.add_argument("--outcomes", default=str(ROOT / "artifacts" / "adaptive" / "runs" / "Adaptive-L"))
    parser.add_argument("--judge-condition", default="adaptive_l", help="Judge folder written by score_paper_eval.py judge-arm.")
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "adaptive" / "calibration.json"))
    parser.add_argument("--report", default=str(ROOT / "results" / "adaptive" / "calibration_report.json"))
    parser.add_argument("--targets", type=float, nargs="+", default=[0.30, 0.25, 0.20])
    args = parser.parse_args()

    global METHOD
    from evomdt.config import AppConfig

    METHOD = AppConfig.load(ROOT / "config.toml").gate.agreement_method
    splits = load_splits()
    calibration = splits["calibration"]
    assert_not_test(calibration)
    lexicon = Lexicon.load(ROOT / "data" / "rules" / "lexicon.json")
    if args.source == "archived":
        rows, labels, used = archived_rows(calibration, lexicon)
    else:
        rows, labels, used = adaptive_rows(Path(args.outcomes), set(calibration), args.judge_condition)
    assert_not_test(used)
    if len(rows) < 30 or len(set(labels)) < 2:
        print(f"Not enough labelled calibration cases ({len(rows)}).")
        return 1

    y = np.array(labels)
    crossfitted = crossfit(rows, labels)
    confidence_only = np.array([r["lowest_confidence"] for r in rows])
    rng = np.random.default_rng(7)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(rows), len(rows))
        if len(set(y[idx])) < 2:
            continue
        diffs.append(auroc(crossfitted[idx], y[idx]) - auroc(confidence_only[idx], y[idx]))
    model = fit_calibrator(rows, labels, fitted_on={"source": args.source, "split": "calibration", "n": len(rows), "positives": int(y.sum()),
                                                    "provisional": args.source == "archived"})
    model.save(args.out)
    fitted = [model.predict(r) for r in rows]
    grid = [round(x, 2) for x in np.arange(0.95, 0.25, -0.05)]
    report = {
        "source": args.source,
        "n": len(rows),
        "low_share": round(1 - y.mean(), 4),
        "label": "LLM judge score > 5 (proxy label, not a physician assessment)",
        "auroc_crossfitted_three_signal": round(auroc(crossfitted, y), 4),
        "auroc_lowest_confidence_only": round(auroc(confidence_only, y), 4),
        "auroc_coordinator_confidence_only": coordinator_auroc(rows, y),
        "auroc_agreement_only": round(auroc(np.array([r["agreement"] for r in rows]), y), 4),
        "agreement_method": METHOD,
        "diagnostic_a9_concept_agreement": appendix_a_diagnostic(rows, labels) if args.source == "archived" else None,
        "auroc_difference_vs_lowest_confidence_95ci": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "contribution_claim": contribution_claim(diffs),
        "ece_in_sample": expected_calibration_error(fitted, labels),
        "coefficients": dict(zip(FEATURES, [round(c, 4) for c in model.coef])),
        "threshold_selection": {str(t): select_threshold(list(crossfitted), list(1 - y), grid, risk_target=t) for t in args.targets},
        "calibrator_path": str(Path(args.out).relative_to(ROOT)) if Path(args.out).is_relative_to(ROOT) else args.out,
        "caveat": "Fitted on baseline (B3-L) outputs; refit on Adaptive-L calibration runs before the freeze." if args.source == "archived" else "",
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "threshold_selection"}, indent=1))
    for target, result in report["threshold_selection"].items():
        print(f"risk target {target}: certified threshold {result['threshold']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
