"""Development, calibration and held-out test splits (blueprint 6.4), fixed by seed and written once.

* development: dev_real_* (20) and dev_medqa (20). Free use.
* calibration: the 118 judged cases (their scores were inspected, so they can NEVER join the test set), plus
  lymphoma cases left over after the test draw, to balance the cancers.
* test: 50 cases per cancer by fixed seed from the remaining real cases. Breast has exactly 50 left.

The manifest is written to results/adaptive/splits.json with a SHA-256 of the test ID list. Re-running with the
same inputs reproduces it; the script refuses to overwrite an existing manifest that differs, so the test set
cannot drift after it is published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "paper_eval"
JUDGED = ROOT / "artifacts" / "paper_eval" / "judge" / "minimaxai_minimax_m3_1_flash" / "evomdt"
CANCERS = ["breast_cancer", "hepatocellular_carcinoma", "lung_adenocarcinoma", "lymphoma"]


def ids_in(path: Path) -> list[str]:
    return [json.loads(line).get("case_id") or json.loads(line).get("qid") for line in path.open(encoding="utf-8") if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--per-cancer", type=int, default=50)
    parser.add_argument("--calibration-lymphoma", type=int, default=30)
    parser.add_argument("--out", default=str(ROOT / "results" / "adaptive" / "splits.json"))
    args = parser.parse_args()

    judged = sorted(p.stem for p in JUDGED.glob("*.json"))
    development = sorted({i for c in CANCERS for i in ids_in(DATA / f"dev_real_{c}.jsonl")} | set(ids_in(DATA / "dev_medqa.jsonl")))
    rng = random.Random(args.seed)
    test: dict[str, list[str]] = {}
    calibration_extra: list[str] = []
    for cancer in CANCERS:
        pool = sorted(set(ids_in(DATA / f"real_{cancer}.jsonl")) - set(judged) - set(development))
        if len(pool) < args.per_cancer:
            print(f"ERROR: {cancer} has only {len(pool)} eligible cases")
            return 1
        drawn = sorted(rng.sample(pool, args.per_cancer))
        test[cancer] = drawn
        if cancer == "lymphoma":
            leftover = sorted(set(pool) - set(drawn))
            calibration_extra = sorted(rng.sample(leftover, min(args.calibration_lymphoma, len(leftover))))
    test_ids = sorted(i for ids in test.values() for i in ids)
    overlap = set(test_ids) & (set(judged) | set(development) | set(calibration_extra))
    assert not overlap, overlap
    manifest = {
        "seed": args.seed,
        "development": development,
        "calibration": sorted(set(judged) | set(calibration_extra)),
        "calibration_judged": judged,
        "test": test,
        "test_sha256": hashlib.sha256("\n".join(test_ids).encode()).hexdigest(),
        "rules": "Calibration cases can never join the test set. Open the test split once, after the freeze.",
    }
    out = Path(args.out)
    if out.exists():
        existing = json.loads(out.read_text(encoding="utf-8"))
        if existing.get("test_sha256") != manifest["test_sha256"]:
            print(f"REFUSED: {out} exists with a different test set ({existing.get('test_sha256', '')[:12]}). Delete it deliberately to redraw.")
            return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"development {len(development)}, calibration {len(manifest['calibration'])}, test {len(test_ids)} "
          f"({', '.join(f'{c}: {len(v)}' for c, v in test.items())}); test sha256 {manifest['test_sha256'][:12]}")
    return 0


def load_splits(path: str | Path = ROOT / "results" / "adaptive" / "splits.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assert_not_test(case_ids, path: str | Path = ROOT / "results" / "adaptive" / "splits.json") -> None:
    """Guard for calibration and tuning code: refuses any held-out test case."""
    manifest = load_splits(path)
    test = {i for ids in manifest["test"].values() for i in ids}
    leaked = sorted(set(case_ids) & test)
    if leaked:
        raise SystemExit(f"REFUSED: {len(leaked)} held-out test case(s) in a tuning input, e.g. {leaked[:3]}")


if __name__ == "__main__":
    sys.exit(main())
