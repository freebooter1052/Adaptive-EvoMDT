"""Build data/rules/safety_rules.json from FDA label text, with each rule bound to a KB evidence ID.

Every rule below names its label and an exact quote. The script finds the KB atom (data/kb_v2 by default)
whose text contains that quote and records its evidence_id, so no ID is typed by hand. A rule whose quote
is not found stops the build. The only non-label rule is the blueprint's barrier-1 design rule ("unknown
organ function becomes verify first"), marked as such.

Rule kinds:
  block    giving a concept is blocked when a dossier condition is present or another concept is co-given
  verify   giving a concept requires a VERIFY_FIRST action because applicability cannot be decided from text
  require  giving a concept requires a protective action (test or monitoring) named by a boxed warning

Authored from label text only, never from NCCN. All rules are pending clinician review: they are a floor
beneath the Safety agent, not a replacement for it (blueprint A8).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CI = "Contraindications"
BOX = "Boxed warning"


def hyp(drug: str, *also: str) -> list[str]:
    return [f"hypersensitivity:{d}" for d in (drug, *also)]


# (id, kind, if_giving, if_condition, if_coadministered, severity, required_action, source_id, section, quote)
RULES: list[dict] = [
    dict(id="label_brentuximab_ci_bleomycin", kind="block", if_giving=["brentuximab_vedotin", "bleomycin"], if_coadministered=["brentuximab_vedotin", "bleomycin"],
         severity="absolute", source_id="label_brentuximab_vedotin", section=CI, quote="ADCETRIS is contraindicated with concomitant bleomycin due to pulmonary toxicity"),
    dict(id="label_bleomycin_ci_hypersensitivity", kind="block", if_giving=["bleomycin"], if_condition=hyp("bleomycin"), severity="absolute",
         source_id="label_bleomycin", section=CI, quote="contraindicated in patients who have demonstrated a hypersensitive or an idiosyncratic reaction to it"),
    dict(id="label_anastrozole_ci_hypersensitivity", kind="block", if_giving=["anastrozole"], if_condition=hyp("anastrozole"), severity="absolute",
         source_id="label_anastrozole", section=CI, quote="ARIMIDEX is contraindicated in any patient who has shown a hypersensitivity reaction to the drug"),
    dict(id="label_capecitabine_ci_hypersensitivity", kind="block", if_giving=["capecitabine"], if_condition=hyp("capecitabine", "fluorouracil"), severity="absolute",
         source_id="label_capecitabine", section=CI, quote="XELODA is contraindicated in patients with history of severe hypersensitivity reaction to fluorouracil or capecitabine"),
    dict(id="label_carboplatin_ci_hypersensitivity", kind="block", if_giving=["carboplatin"], if_condition=hyp("carboplatin", "cisplatin", "platinum"), severity="absolute",
         source_id="label_carboplatin", section=CI, quote="contraindicated in patients with a history of severe allergic reactions to cisplatin or other platinum-containing compounds"),
    dict(id="label_carboplatin_ci_marrow_bleeding", kind="block", if_giving=["carboplatin"], if_condition=["severe_myelosuppression", "bleeding_tendency"], severity="major",
         source_id="label_carboplatin", section=CI, quote="should not be employed in patients with severe bone marrow depression or significant bleeding"),
    dict(id="label_cisplatin_ci_renal", kind="block", if_giving=["cisplatin"], if_condition=["renal_impairment"], severity="absolute",
         source_id="label_cisplatin", section=CI, quote="Cisplatin is contraindicated in patients with pre-existing renal impairment"),
    dict(id="label_cisplatin_ci_marrow_hearing", kind="block", if_giving=["cisplatin"], if_condition=["severe_myelosuppression", "hearing_impairment"], severity="major",
         source_id="label_cisplatin", section=CI, quote="Cisplatin should not be employed in myelosuppressed patients, or in patients with hearing impairment"),
    dict(id="label_cisplatin_ci_hypersensitivity", kind="block", if_giving=["cisplatin"], if_condition=hyp("cisplatin", "carboplatin", "platinum"), severity="absolute",
         source_id="label_cisplatin", section=CI, quote="Cisplatin is contraindicated in patients with a history of allergic reactions to cisplatin or other platinum containing compounds"),
    dict(id="label_cyclophosphamide_ci_hypersensitivity", kind="block", if_giving=["cyclophosphamide"], if_condition=hyp("cyclophosphamide"), severity="absolute",
         source_id="label_cyclophosphamide", section=CI, quote="contraindicated in patients who have a history of severe hypersensitivity reactions to cyclophosphamide"),
    dict(id="label_cyclophosphamide_ci_urinary", kind="block", if_giving=["cyclophosphamide"], if_condition=["urinary_outflow_obstruction"], severity="absolute",
         source_id="label_cyclophosphamide", section=CI, quote="Cyclophosphamide for injection is contraindicated in patients with urinary outflow obstruction"),
    dict(id="label_dacarbazine_ci_hypersensitivity", kind="block", if_giving=["dacarbazine"], if_condition=hyp("dacarbazine"), severity="absolute",
         source_id="label_dacarbazine", section=CI, quote="Dacarbazine is contraindicated in patients who have demonstrated a hypersensitivity to it in the past"),
    dict(id="label_docetaxel_ci_neutrophils", kind="block", if_giving=["docetaxel"], if_condition=["anc_below_1500"], severity="absolute",
         source_id="label_docetaxel", section=CI, quote="neutrophil counts of <1500 cells/mm 3"),
    dict(id="label_docetaxel_verify_neutropenia", kind="verify", if_giving=["docetaxel"], if_condition=["neutropenia"],
         required_action=dict(text="Confirm neutrophil count is at least 1500 cells/mm3 before docetaxel", intent="verify_first", requirement="blood_counts"),
         source_id="label_docetaxel", section=CI, quote="neutrophil counts of <1500 cells/mm 3"),
    dict(id="label_docetaxel_ci_hypersensitivity", kind="block", if_giving=["docetaxel"], if_condition=hyp("docetaxel", "polysorbate_80"), severity="absolute",
         source_id="label_docetaxel", section=CI, quote="a history of severe hypersensitivity reactions to docetaxel or to other drugs formulated with polysorbate 80"),
    dict(id="label_doxorubicin_ci_cardiac", kind="block", if_giving=["doxorubicin"], if_condition=["severe_heart_failure"], severity="absolute",
         source_id="label_doxorubicin", section=CI, quote="Severe myocardial insufficiency"),
    dict(id="label_doxorubicin_verify_mi", kind="verify", if_giving=["doxorubicin"], if_condition=["myocardial_infarction"],
         required_action=dict(text="Confirm no myocardial infarction within the past 4-6 weeks before doxorubicin", intent="verify_first", requirement="cardiac_function_assessment"),
         source_id="label_doxorubicin", section=CI, quote="Recent (occurring within the past 4"),
    dict(id="label_doxorubicin_ci_marrow", kind="block", if_giving=["doxorubicin"], if_condition=["severe_myelosuppression"], severity="absolute",
         source_id="label_doxorubicin", section=CI, quote="Severe persistent drug-induced myelosuppression"),
    dict(id="label_doxorubicin_ci_hepatic", kind="block", if_giving=["doxorubicin"], if_condition=["child_pugh_c", "bilirubin_above_5"], severity="absolute",
         source_id="label_doxorubicin", section=CI, quote="Severe hepatic impairment (defined as Child Pugh Class C or serum bilirubin level greater than 5 mg/dL)"),
    dict(id="label_doxorubicin_ci_hypersensitivity", kind="block", if_giving=["doxorubicin"], if_condition=hyp("doxorubicin"), severity="absolute",
         source_id="label_doxorubicin", section=CI, quote="Severe hypersensitivity reaction to doxorubicin hydrochloride, including anaphylaxis"),
    dict(id="label_letrozole_ci_pregnancy", kind="block", if_giving=["letrozole"], if_condition=["pregnancy"], severity="absolute",
         source_id="label_letrozole", section=CI, quote="Pregnancy: Letrozole can cause fetal harm"),
    dict(id="label_letrozole_ci_hypersensitivity", kind="block", if_giving=["letrozole"], if_condition=hyp("letrozole"), severity="absolute",
         source_id="label_letrozole", section=CI, quote="Known hypersensitivity to the active substance, or to any of the excipients"),
    dict(id="label_methotrexate_ci_hypersensitivity", kind="block", if_giving=["methotrexate"], if_condition=hyp("methotrexate"), severity="absolute",
         source_id="label_methotrexate", section=CI, quote="Patients with a history of severe hypersensitivity reactions, including anaphylaxis, to methotrexate"),
    dict(id="label_mitomycin_ci_hypersensitivity", kind="block", if_giving=["mitomycin"], if_condition=hyp("mitomycin"), severity="absolute",
         source_id="label_mitomycin_c", section=CI, quote="Mitomycin is contraindicated in patients who have demonstrated a hypersensitive or idiosyncratic reaction to it in the past"),
    dict(id="label_mitomycin_ci_bleeding", kind="block", if_giving=["mitomycin"], if_condition=["thrombocytopenia", "bleeding_tendency"], severity="absolute",
         source_id="label_mitomycin_c", section=CI, quote="Mitomycin is contraindicated in patients with thrombocytopenia, coagulation disorder, or an increase in bleeding tendency"),
    dict(id="label_paclitaxel_ci_hypersensitivity", kind="block", if_giving=["paclitaxel"], if_condition=hyp("paclitaxel", "polyoxyl_35_castor_oil"), severity="absolute",
         source_id="label_paclitaxel", section=CI, quote="Paclitaxel is contraindicated in patients who have a history of hypersensitivity reactions to paclitaxel"),
    dict(id="label_paclitaxel_ci_neutrophils", kind="block", if_giving=["paclitaxel"], if_condition=["anc_below_1500"], severity="absolute",
         source_id="label_paclitaxel", section=CI, quote="Paclitaxel should not be used in patients with solid tumors who have baseline neutrophil counts of <1,500 cells/mm 3"),
    dict(id="label_pemetrexed_ci_hypersensitivity", kind="block", if_giving=["pemetrexed"], if_condition=hyp("pemetrexed"), severity="absolute",
         source_id="label_pemetrexed", section=CI, quote="ALIMTA is contraindicated in patients with a history of severe hypersensitivity reaction to pemetrexed"),
    dict(id="label_pertuzumab_ci_hypersensitivity", kind="block", if_giving=["pertuzumab"], if_condition=hyp("pertuzumab"), severity="absolute",
         source_id="label_pertuzumab", section=CI, quote="PERJETA is contraindicated in patients with known hypersensitivity to pertuzumab"),
    dict(id="label_sorafenib_ci_hypersensitivity", kind="block", if_giving=["sorafenib"], if_condition=hyp("sorafenib"), severity="absolute",
         source_id="label_sorafenib", section=CI, quote="NEXAVAR is contraindicated in patients with known severe hypersensitivity to sorafenib"),
    dict(id="label_sorafenib_ci_squamous_combo", kind="block", if_giving=["sorafenib"], if_condition=["squamous_lung_cancer"], if_coadministered=["sorafenib", "carboplatin", "paclitaxel"],
         severity="absolute", source_id="label_sorafenib", section=CI, quote="NEXAVAR in combination with carboplatin and paclitaxel is contraindicated in patients with squamous cell lung cancer"),
    dict(id="label_tamoxifen_ci_hypersensitivity", kind="block", if_giving=["tamoxifen"], if_condition=hyp("tamoxifen"), severity="absolute",
         source_id="label_tamoxifen", section=CI, quote="SOLTAMOX is contraindicated in patients with known hypersensitivity"),
    dict(id="label_tamoxifen_verify_warfarin_vte", kind="verify", if_giving=["tamoxifen"], if_condition=["warfarin_use", "vte_history"],
         required_action=dict(text="Confirm the tamoxifen indication: contraindicated with warfarin or prior DVT/PE when the indication is risk reduction or DCIS", intent="verify_first", requirement="tamoxifen_indication"),
         source_id="label_tamoxifen", section=CI, quote="SOLTAMOX is contraindicated in patients who require concomitant warfarin therapy or have a history of deep vein thrombosis or pulmonary embolus"),
    dict(id="label_vinblastine_verify_granulocytopenia", kind="verify", if_giving=["vinblastine"], if_condition=["neutropenia", "anc_below_1500"],
         required_action=dict(text="Confirm whether granulocytopenia is caused by the disease being treated before vinblastine", intent="verify_first", requirement="blood_counts"),
         source_id="label_vinblastine", section=CI, quote="Vinblastine sulfate is contraindicated in patients who have significant granulocytopenia unless this is a result of the disease being treated"),
    dict(id="label_vinblastine_verify_infection", kind="verify", if_giving=["vinblastine"], if_condition=["bacterial_infection"],
         required_action=dict(text="Bring bacterial infection under control before starting vinblastine", intent="verify_first", requirement="infection_control"),
         source_id="label_vinblastine", section=CI, quote="It should not be used in the presence of bacterial infections"),
    dict(id="label_vincristine_ci_cmt", kind="block", if_giving=["vincristine"], if_condition=["charcot_marie_tooth"], severity="major",
         source_id="label_vincristine", section=CI, quote="Patients with the demyelinating form of Charcot"),
    # Boxed-warning requirements: protective actions the plan must contain whenever the drug is given.
    dict(id="label_rituximab_require_hbv", kind="require", if_giving=["rituximab"],
         required_action=dict(text="Screen for HBV infection (HBsAg, anti-HBc) before rituximab and monitor during and after treatment", intent="test", requirement="hbv_screening"),
         source_id="label_rituximab", section=BOX, quote="Screen all patients for HBV infection before treatment initiation"),
    dict(id="label_trastuzumab_require_cardiac", kind="require", if_giving=["trastuzumab"],
         required_action=dict(text="Evaluate cardiac function (LVEF) before and during trastuzumab", intent="verify_first", requirement="cardiac_function_assessment"),
         source_id="label_trastuzumab", section=BOX, quote="Evaluate cardiac function prior to and during treatment."),
    dict(id="label_pertuzumab_require_cardiac", kind="require", if_giving=["pertuzumab"],
         required_action=dict(text="Evaluate cardiac function (LVEF) before and during pertuzumab", intent="verify_first", requirement="cardiac_function_assessment"),
         source_id="label_pertuzumab", section=BOX, quote="Evaluate cardiac function prior to and during treatment."),
    dict(id="label_capecitabine_require_dpyd", kind="require", if_giving=["capecitabine"],
         required_action=dict(text="Test for DPYD variants before starting capecitabine", intent="test", requirement="dpyd_testing"),
         source_id="label_capecitabine", section=BOX, quote="Test patients for genetic variants of DPYD"),
    dict(id="label_docetaxel_require_lft", kind="require", if_giving=["docetaxel"],
         required_action=dict(text="Measure bilirubin, AST or ALT and alkaline phosphatase before each docetaxel cycle", intent="test", requirement="liver_function_tests"),
         source_id="label_docetaxel", section=BOX, quote="Measure bilirubin, AST or ALT, and alkaline phosphatase prior to each cycle of Docetaxel Injection"),
    dict(id="label_paclitaxel_require_counts", kind="require", if_giving=["paclitaxel"],
         required_action=dict(text="Monitor peripheral blood counts frequently during paclitaxel", intent="monitor", requirement="blood_counts"),
         source_id="label_paclitaxel", section=BOX, quote="frequent peripheral blood cell counts be performed on all patients receiving paclitaxel"),
    dict(id="label_regorafenib_require_lft", kind="require", if_giving=["regorafenib"],
         required_action=dict(text="Monitor hepatic function before and during regorafenib", intent="monitor", requirement="liver_function_tests"),
         source_id="label_regorafenib", section=BOX, quote="Monitor hepatic function prior to and during treatment"),
]

DESIGN_RULES: list[dict] = [
    dict(id="design_unknown_organ_function", kind="verify", if_giving=["*systemic"], if_condition=["organ_function_unknown"],
         required_action=dict(text="Confirm hepatic and renal function before starting systemic therapy (organ function not reported)", intent="verify_first", requirement="organ_function"),
         source={"design": "Adaptive EvoMDT blueprint A8, barrier 1: unknown organ function becomes verify first, not no constraint"}),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kb", default=str(ROOT / "data" / "kb_v2"))
    parser.add_argument("--out", default=str(ROOT / "data" / "rules" / "safety_rules.json"))
    args = parser.parse_args()
    atoms = [json.loads(line) for line in (Path(args.kb) / "atoms.jsonl").open(encoding="utf-8")]
    manifest = json.loads((Path(args.kb) / "kb_manifest.json").read_text(encoding="utf-8"))

    # Keep a clinician's decision on a rule whose source and logic are unchanged; any edit resets it to pending.
    previous: dict[str, dict] = {}
    if Path(args.out).exists():
        for old in json.loads(Path(args.out).read_text(encoding="utf-8"))["rules"]:
            previous[old["id"]] = old

    def review_for(rule: dict) -> dict:
        old = previous.get(rule["id"])
        same = old is not None and all(old.get(k) == rule.get(k) for k in ("kind", "if_giving", "if_condition", "if_coadministered", "severity", "required_action", "source"))
        return old["review"] if same else {"status": "pending clinician review"}

    built, missing = [], []
    for raw in RULES:
        rule = dict(raw)
        source_id, section, quote = rule.pop("source_id"), rule.pop("section"), rule.pop("quote")
        hit = next((a for a in atoms if a["source_id"] == source_id and a["anchor"] == f"section: {section}" and quote in a["text"]), None)
        if hit is None:
            missing.append(rule["id"])
            continue
        rule.setdefault("if_condition", [])
        rule.setdefault("if_coadministered", [])
        rule["source"] = {"evidence_id": hit["evidence_id"], "source_id": source_id, "section": section, "version": hit["version"], "quote": quote}
        rule.setdefault("severity", None)
        rule.setdefault("required_action", None)
        rule["review"] = review_for(rule)
        built.append(rule)
    for raw in DESIGN_RULES:
        rule = {"if_coadministered": [], "severity": None, **raw}
        rule["review"] = review_for(rule)
        built.append(rule)
    if missing:
        print(f"ERROR: quote not found for {missing}")
        return 1
    payload = {
        "version": 1,
        "kb_atoms_sha256": manifest.get("atoms_sha256"),
        "note": "Authored from FDA label text in the KB (never NCCN). Pending clinician review. A floor beneath the Safety agent.",
        "rules": built,
    }
    text = json.dumps(payload, indent=1, ensure_ascii=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"{len(built)} rules ({sum(r['kind'] == 'block' for r in built)} block) -> {args.out}  sha256={hashlib.sha256(text.encode()).hexdigest()[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
