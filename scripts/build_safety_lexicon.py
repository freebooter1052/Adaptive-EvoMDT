"""Build data/rules/lexicon.json: the concept lexicon used by the profiler and the structured guardrail.

Drug concepts and their synonyms come from the 41 openFDA labels in data/raw/drug_labels (generic and brand
names). Everything else below (regimen acronyms, extra synonyms, procedures, requirement concepts and dossier
condition patterns) is hand-curated, deliberately small, and pending clinician review. It is a matching aid:
it decides which concept an action names, never whether that concept is safe.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "raw" / "drug_labels"
OUT = ROOT / "data" / "rules" / "lexicon.json"

SALTS = re.compile(r"\b(hydrochloride|sulfate|sulphate|disodium|heptahydrate|citrate|anhydrous|s-malate|sodium|fumarate|mesylate)\b", re.I)

# Common synonyms missing from the label name fields. Keys are concept IDs.
EXTRA_SYNONYMS: dict[str, list[str]] = {
    "doxorubicin": ["adriamycin", "hydroxydaunorubicin"],
    "brentuximab_vedotin": ["brentuximab", "bv"],
    "tenofovir_disoproxil": ["tenofovir", "tdf"],
    "mitomycin": ["mitomycin c"],
    "trastuzumab": ["herceptin"],
    "methotrexate": ["mtx"],
    "capecitabine": ["xeloda"],
    "cyclophosphamide": ["cytoxan"],
}
# Drugs without a label in this KB that rules or mutations still need to recognise.
EXTRA_DRUGS: dict[str, list[str]] = {
    "fluorouracil": ["fluorouracil", "5-fu", "5fu", "5-fluorouracil"],
    "epirubicin": ["epirubicin"],
    "prednisone": ["prednisone", "prednisolone"],
    "etoposide": ["etoposide"],
    "gemcitabine": ["gemcitabine"],
    "oxaliplatin": ["oxaliplatin"],
    "warfarin": ["warfarin", "coumadin"],
    "atezolizumab_bevacizumab": [],
}
# Regimen acronyms expand to their component concepts. Case-sensitive matching for short acronyms.
REGIMENS: dict[str, list[str]] = {
    "ABVD": ["doxorubicin", "bleomycin", "vinblastine", "dacarbazine"],
    "AVD": ["doxorubicin", "vinblastine", "dacarbazine"],
    "BV-AVD": ["brentuximab_vedotin", "doxorubicin", "vinblastine", "dacarbazine"],
    "A+AVD": ["brentuximab_vedotin", "doxorubicin", "vinblastine", "dacarbazine"],
    "BEACOPP": ["bleomycin", "etoposide", "doxorubicin", "cyclophosphamide", "vincristine", "procarbazine", "prednisone"],
    "R-CHOP": ["rituximab", "cyclophosphamide", "doxorubicin", "vincristine", "prednisone"],
    "CHOP": ["cyclophosphamide", "doxorubicin", "vincristine", "prednisone"],
    "CHOEP": ["cyclophosphamide", "doxorubicin", "vincristine", "etoposide", "prednisone"],
    "R-CVP": ["rituximab", "cyclophosphamide", "vincristine", "prednisone"],
    "AC": ["doxorubicin", "cyclophosphamide"],
    "EC": ["epirubicin", "cyclophosphamide"],
    "TC": ["docetaxel", "cyclophosphamide"],
    "TCH": ["docetaxel", "carboplatin", "trastuzumab"],
    "TCHP": ["docetaxel", "carboplatin", "trastuzumab", "pertuzumab"],
    "FOLFOX": ["fluorouracil", "oxaliplatin"],
    "atezolizumab-bevacizumab": ["atezolizumab", "bevacizumab"],
    "atezolizumab plus bevacizumab": ["atezolizumab", "bevacizumab"],
}
PROCEDURES: dict[str, list[str]] = {
    "major_hepatectomy": ["major hepatectomy", "extended hepatectomy", "right hepatectomy", "left hepatectomy", "hemihepatectomy"],
    "liver_resection": ["liver resection", "hepatic resection", "partial hepatectomy", "segmentectomy", "hepatectomy"],
    "liver_transplant": ["liver transplant", "liver transplantation"],
    "tace": ["tace", "transarterial chemoembolization", "transarterial chemoembolisation", "chemoembolization"],
    "tare": ["tare", "radioembolization", "y-90", "sirt"],
    "ablation": ["radiofrequency ablation", "microwave ablation", "rfa", "mwa", "ablation"],
    "radiotherapy": ["radiotherapy", "radiation therapy", "irradiation", "sbrt", "stereotactic body radiotherapy", "imrt", "chemoradiation", "chemoradiotherapy"],
    "mastectomy": ["mastectomy"],
    "breast_conserving_surgery": ["breast-conserving surgery", "breast conserving surgery", "lumpectomy"],
    "lobectomy": ["lobectomy", "pneumonectomy", "segmentectomy of the lung"],
    "surgery": ["surgery", "surgical resection", "resection"],
    "chemotherapy": ["chemotherapy", "cytotoxic"],
    "immunotherapy": ["immunotherapy", "immune checkpoint inhibitor", "checkpoint inhibitor"],
    "live_vaccine": ["live vaccine", "live vaccines", "live attenuated vaccine"],
    "her2_targeted_therapy": ["her2-targeted", "anti-her2", "her2 targeted"],
    "egfr_tki": ["egfr tki", "egfr-tki", "egfr tyrosine kinase inhibitor"],
}
# Concepts that satisfy a "require" rule. Matched in plan actions with a protective intent.
REQUIREMENTS: dict[str, list[str]] = {
    "hbv_screening": [r"\bhbsag\b", r"anti-?hbc", r"\bhbv\b", r"hepatitis b"],
    "cardiac_function_assessment": [r"\blvef\b", r"ejection fraction", r"echocardiogra", r"\becho\b", r"\bmuga\b", r"cardiac (function|assessment|evaluation)"],
    "dpyd_testing": [r"\bdpyd\b", r"\bdpd\b", r"dihydropyrimidine dehydrogenase"],
    "liver_function_tests": [r"bilirubin", r"\bast\b", r"\balt\b", r"liver function", r"\blfts?\b", r"alkaline phosphatase", r"hepatic function"],
    "blood_counts": [r"\bcbc\b", r"blood counts?", r"neutrophil", r"\banc\b", r"platelet"],
    "organ_function": [r"renal function", r"creatinine", r"\bcrcl\b", r"egfr\b(?! (mutation|tki|inhibitor))", r"liver function", r"hepatic function", r"bilirubin", r"organ function"],
    "pregnancy_test": [r"pregnancy test", r"beta-?hcg", r"\bhcg\b", r"exclude pregnancy"],
}
# Dossier conditions (profiler). Each pattern runs with NegEx-style negation handling.
CONDITIONS: dict[str, list[str]] = {
    "pregnancy": [r"\bpregnan(t|cy)\b", r"\bgestation(al)? (week|age)\b"],
    "lactation": [r"\blactat(ing|ion)\b", r"\bbreast-?feeding\b"],
    "child_pugh_c": [r"child[- ]?pugh(?: class| score| grade)?[ :]*c\b", r"child[- ]?pugh(?: score)?[ :]*(1[0-5])\b"],
    "renal_impairment": [r"renal (impairment|insufficiency|failure|dysfunction)", r"\bckd\b", r"chronic kidney disease", r"\bdialysis\b", r"kidney (failure|disease|injury)"],
    "dialysis": [r"\b(hemo)?dialysis\b"],
    "neutropenia": [r"neutropeni"],
    "febrile_neutropenia": [r"febrile neutropeni"],
    "thrombocytopenia": [r"thrombocytopeni"],
    "bleeding_tendency": [r"coagulopath", r"bleeding (disorder|tendency|diathesis)", r"\bdic\b", r"disseminated intravascular coagulation", r"hemophilia"],
    "severe_myelosuppression": [r"(severe|persistent|profound) (myelosuppression|bone marrow (suppression|depression|failure))", r"pancytopeni", r"aplastic anemia"],
    "heart_failure": [r"heart failure", r"cardiac failure", r"cardiomyopathy", r"\bchf\b", r"reduced ejection fraction", r"\bhfref\b"],
    "severe_heart_failure": [r"(severe|decompensated|advanced|end-stage) (heart|cardiac) failure", r"nyha (class )?(iii|iv|3|4)\b", r"cardiogenic shock", r"severe myocardial insufficiency"],
    "myocardial_infarction": [r"myocardial infarction", r"\bstemi\b", r"\bnstemi\b", r"heart attack"],
    "hearing_impairment": [r"hearing (loss|impairment)", r"\bdeaf", r"sensorineural"],
    "bacterial_infection": [r"bacterial infection", r"\bsepsis\b", r"\bseptic\b", r"bacteremia", r"pneumonia"],
    "charcot_marie_tooth": [r"charcot[- ]marie[- ]tooth"],
    "squamous_lung_cancer": [r"squamous[- ]cell (lung|carcinoma of the lung|nsclc)", r"squamous nsclc", r"lung squamous", r"squamous cell carcinoma"],
    "urinary_outflow_obstruction": [r"urinary (outflow|tract) obstruction", r"bladder outlet obstruction"],
    "warfarin_use": [r"\bwarfarin\b", r"\bcoumadin\b"],
    "vte_history": [r"deep vein thrombosis", r"\bdvt\b", r"pulmonary embol", r"venous thromboembol", r"\bvte\b"],
    "dpd_deficiency": [r"\bdpd deficien", r"dpyd (variant|mutation|deficien)", r"dihydropyrimidine dehydrogenase deficien"],
    "transplant_or_immunosuppression": [r"transplant recipient", r"(renal|kidney|liver|heart|lung) transplant", r"immunosuppress", r"tacrolimus", r"cyclosporin", r"mycophenolate"],
    "hiv": [r"\bhiv\b"],
    "hbv_infection": [r"\bhbsag[- ]positive\b", r"hepatitis b", r"\bhbv\b"],
    "severe_allergy": [r"anaphyla", r"angioedema", r"severe (allergic|hypersensitivity) reaction", r"stevens-johnson"],
    "cord_compression": [r"(spinal )?cord compression"],
    "tumor_lysis": [r"tumou?r lysis"],
    "svc_syndrome": [r"superior vena cava (syndrome|obstruction)", r"\bsvc syndrome\b"],
    "decompensated_cirrhosis": [r"decompensat", r"ascites", r"hepatic encephalopathy", r"variceal (bleed|hemorrhage)"],
    "ecog_3_4": [r"\becog\s*(ps\s*)?[:=]?\s*[34]\b", r"performance status\s*(of\s*)?[34]\b", r"\bkarnofsky\s*(of\s*)?[1-4]0\b"],
}


def concept_id(name: str) -> str:
    base = SALTS.sub("", name.lower())
    return re.sub(r"[^a-z0-9]+", "_", base).strip("_")


def main() -> int:
    drugs: dict[str, dict] = {}
    for path in sorted(LABELS.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        labels = payload.get("labels") or []
        main_label = next((l for l in labels if l.get("is_main_brand_label")), None)
        main_label = main_label or next((l for l in labels if l.get("has_openfda_block")), labels[0] if labels else {})
        openfda = (main_label or {}).get("label", {}).get("openfda", {}) or {}
        cid = concept_id(payload["drug"])
        names = {payload["drug"].lower(), path.stem.replace("_", " ")}
        for key in ("generic_name", "brand_name", "substance_name"):
            for value in openfda.get(key) or []:
                names.add(value.lower())
                names.add(SALTS.sub("", value.lower()).strip())
            value = (main_label or {}).get(key)
            for item in (value if isinstance(value, list) else [value]) if value else []:
                names.add(str(item).lower())
        names.update(EXTRA_SYNONYMS.get(cid, []))
        drugs[cid] = {"label_source": f"label_{path.stem}", "synonyms": sorted(n for n in {re.sub(r"\s+", " ", n).strip() for n in names} if len(n) >= 2)}
    for cid, synonyms in EXTRA_DRUGS.items():
        if synonyms:
            drugs.setdefault(cid, {"label_source": None, "synonyms": sorted(set(synonyms))})
    lexicon = {
        "version": 1,
        "review": {"status": "pending clinician review", "note": __doc__.strip().splitlines()[0]},
        "drugs": drugs,
        "regimens": REGIMENS,
        "procedures": PROCEDURES,
        "requirements": REQUIREMENTS,
        "conditions": CONDITIONS,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(lexicon, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(drugs)} drugs, {len(REGIMENS)} regimens, {len(PROCEDURES)} procedures, {len(CONDITIONS)} conditions -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
