"""Freeze manifest (blueprint 5.6 phase 7): hashes of everything that determines the results.

Writes results/adaptive/freeze_manifest.json with SHA-256 hashes of the code (evomdt/, scripts/), config.toml,
data/rules/*, the KB manifest, the calibrator, the evolution state and the split's test-ID hash. Publish the
manifest (and the final audit head hashes) with the paper. ``verify_freeze`` reports every mismatch; the
evaluation runner refuses to open the test split unless it returns none.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results" / "adaptive" / "freeze_manifest.json"
TRACKED = [
    ("code", ["evomdt/**/*.py", "scripts/*.py", "main.py"]),
    ("config", ["config.toml"]),
    ("rules", ["data/rules/*.json"]),
    ("kb", ["data/kb_v2/kb_manifest.json"]),
    ("calibration", ["artifacts/adaptive/calibration.json"]),
    ("evolution_state", ["artifacts/paper_eval/evolution_state.json"]),
    ("splits", ["results/adaptive/splits.json"]),
    ("clinician_review", ["results/adaptive/clinician_review/*"]),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def current_hashes() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for group, patterns in TRACKED:
        files = sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file() and "__pycache__" not in p.parts})
        out[group] = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in files}
    return out


def verify_freeze(path: Path = MANIFEST) -> list[str]:
    if not path.exists():
        return ["no freeze manifest (run scripts/freeze.py)"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    frozen = manifest["hashes"]
    now = current_hashes()
    problems = []
    if not manifest.get("clinician_review_complete", False):
        problems.append("manifest was written without a complete clinician review (dry run): not valid for the test split")
    for group in frozen:
        for name, digest in frozen[group].items():
            if now.get(group, {}).get(name) != digest:
                problems.append(f"{group}: {name} changed or missing")
        for name in set(now.get(group, {})) - set(frozen[group]):
            problems.append(f"{group}: {name} added after the freeze")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["write", "verify"])
    parser.add_argument("--note", default="")
    parser.add_argument("--allow-unreviewed", action="store_true", help="Dry runs only; recorded in the manifest.")
    args = parser.parse_args()
    if args.action == "verify":
        problems = verify_freeze()
        print("freeze verified" if not problems else "\n".join(problems))
        return 1 if problems else 0
    if MANIFEST.exists() and not verify_freeze():
        print("Manifest already matches the tree; nothing to do.")
        return 0
    # Decision 2026-11-08: clinician review of rules, red flags, removal classes, mutations and the margin is
    # mandatory before the freeze.
    sys.path.insert(0, str(ROOT / "scripts"))
    from clinician_review import problems as review_problems

    open_review = review_problems()
    if open_review and not args.allow_unreviewed:
        print("REFUSED: clinician review is not complete:\n- " + "\n- ".join(open_review))
        print("Run scripts/clinician_review.py export, have the sheets reviewed, then apply. "
              "--allow-unreviewed exists for dry runs only and is recorded in the manifest.")
        return 1
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT).stdout.strip())
    except Exception:
        commit, dirty = "unknown", True
    manifest = {
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": commit,
        "working_tree_dirty": dirty,
        "note": args.note or "Tag this commit and pre-register before opening the test split.",
        "clinician_review_complete": not open_review,
        "clinician_review_open_items": open_review,
        "hashes": current_hashes(),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {MANIFEST} ({sum(len(v) for v in manifest['hashes'].values())} files; dirty tree: {dirty})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
