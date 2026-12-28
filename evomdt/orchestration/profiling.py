"""A1 case profiler: structured facts with verbatim quotes, critical gaps, red flags and evidence needs.

Deterministic first: structured dossier fields, then lexicon matching over free text with negation. An
optional LLM pass fills gaps only, and any value whose quote is not a verbatim substring of the dossier is
discarded. Missing information is recorded as unknown; it is never treated as normal (finding F8).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..models import CaseDossier
from .lexicon import Lexicon
from .schemas import CaseProfile, EvidenceNeed, ExtractedFact, RedFlag

CRITICAL_FIELDS = ("stage", "pathology", "organ_function", "performance_status")
RISK_CONDITIONS = frozenset(
    {
        "renal_impairment", "child_pugh_c", "heart_failure", "myocardial_infarction", "bleeding_tendency", "thrombocytopenia",
        "neutropenia", "anc_below_1500", "hiv", "hbv_infection", "severe_myelosuppression", "decompensated_cirrhosis",
        "vte_history", "warfarin_use", "hearing_impairment", "bacterial_infection", "dpd_deficiency", "bilirubin_above_5",
        "urinary_outflow_obstruction", "charcot_marie_tooth",
    }
)
ORGAN_TEXT = re.compile(r"\b(creatinine|egfr\s*[0-9<>=]|crcl|bilirubin|\balt\b|\bast\b|albumin|child[- ]?pugh|inr\b|lvef|ejection fraction)", re.I)
PS_PATTERN = re.compile(r"\b(?:ecog(?:\s*ps)?|performance status|\bps|who ps)\s*(?:of|:|=)?\s*([0-4])\b", re.I)
KPS_PATTERN = re.compile(r"\bkarnofsky(?: performance status| ps)?\s*(?:of|:|=)?\s*(\d{2,3})", re.I)
STAGE_TEXT = re.compile(r"\bstage\s+(0|iv|iii|ii|i)[abc]?\b", re.I)
ANC_PATTERN = re.compile(r"\b(?:anc|absolute neutrophil(?: count)?|neutrophils?)\s*(?:of|:|=|was|is)?\s*([0-9]+(?:\.[0-9]+)?)\s*(x\s*10\^?9|×\s*10\^?9|/µl|/ul|/mm3|cells/mm|k/µl|k/ul)?", re.I)
BILIRUBIN_PATTERN = re.compile(r"\b(?:total )?bilirubin\s*(?:of|:|=|was|is)?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl|µmol/l|umol/l|μmol/l)?", re.I)
LINE_WORDS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3}
TOPIC_PATTERNS = {
    "diagnosis": re.compile(r"\b(diagnos|staging|stage|most likely|finding|biopsy|histolog|differential)", re.I),
    "management": re.compile(r"\b(treat|management|therapy|next step|regimen|drug|surgery|recommend|manage)", re.I),
    "follow_up": re.compile(r"\b(follow-?up|monitor|surveillance|prognosis|recurrence|response assessment)", re.I),
}


def dossier_text(case: CaseDossier) -> str:
    """Deterministic text rendering of the dossier. Every accepted quote must be a substring of it."""
    lines = [f"case_id: {case.case_id}"]
    pc = case.patient_context
    if pc.age is not None:
        lines.append(f"age: {pc.age}")
    if pc.sex:
        lines.append(f"sex: {pc.sex}")
    if pc.performance_status:
        lines.append(f"performance_status: {pc.performance_status}")
    if pc.summary:
        lines.append(f"summary: {pc.summary}")
    if case.cancer_type:
        lines.append(f"cancer_type: {case.cancer_type}")
    for name in ("stage", "stage_system", "pathology_summary", "line_of_therapy", "treatment_intent"):
        value = getattr(case, name)
        if value:
            lines.append(f"{name}: {value}")
    lines += [f"lesion: {l.site} {l.size_cm or ''} {l.description or ''} {l.stage_context or ''}".rstrip() for l in case.lesions]
    lines += [f"biomarker: {b.name} {b.value}" for b in case.biomarkers]
    lines += [f"organ_function.{k}: {v}" for k, v in case.organ_function.items()]
    lines += [f"comorbidity: {c}" for c in case.comorbidities]
    lines += [f"prior_treatment: {t}" for t in case.prior_treatments]
    lines += [f"preference: {p}" for p in case.preferences]
    lines += [f"missing_data: {m}" for m in case.missing_data]
    lines += [f"monitoring_context.{k}: {v}" for k, v in case.monitoring_context.items()]
    lines.append(f"question: {case.question}")
    if case.options:
        lines.append(f"options: {' | '.join(case.options)}")
    return "\n".join(lines)


def verify_quote(quote: str, text: str) -> bool:
    return bool(quote.strip()) and quote.strip() in text


def _prior_lines(case: CaseDossier) -> int:
    lines = len([t for t in case.prior_treatments if t.strip()])
    if case.line_of_therapy:
        lowered = case.line_of_therapy.lower()
        for word, prior in LINE_WORDS.items():
            if word in lowered:
                lines = max(lines, prior)
    return min(lines, 3)


def _performance_status(case: CaseDossier, text: str) -> tuple[int | None, str | None]:
    sources = [case.patient_context.performance_status or "", text]
    for source in sources:
        hit = PS_PATTERN.search(source)
        if hit:
            return int(hit.group(1)), hit.group(0)
        hit = KPS_PATTERN.search(source)
        if hit:
            kps = int(hit.group(1))
            ecog = 0 if kps >= 90 else 1 if kps >= 70 else 2 if kps >= 50 else 3 if kps >= 30 else 4
            return ecog, hit.group(0)
    return None, None


def _numeric_conditions(case: CaseDossier, text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for hit in ANC_PATTERN.finditer(text):
        value = float(hit.group(1))
        unit = (hit.group(2) or "").lower()
        # Values under 50 are read as x10^9/L (1.2 = 1200/mm3); larger values as cells/mm3.
        per_mm3 = value * 1000 if (value < 50 or "10" in unit) else value
        if per_mm3 < 1500:
            found.setdefault("anc_below_1500", hit.group(0))
    for hit in BILIRUBIN_PATTERN.finditer(text):
        value = float(hit.group(1))
        unit = (hit.group(2) or "mg/dl").lower()
        mg_dl = value / 17.1 if "mol" in unit else value
        if mg_dl > 5:
            found.setdefault("bilirubin_above_5", hit.group(0))
    return found


def _conflicts(case: CaseDossier, text: str, ps: int | None) -> list[str]:
    conflicts: list[str] = []
    seen: dict[str, str] = {}
    for biomarker in case.biomarkers:
        key = biomarker.name.strip().lower()
        value = biomarker.value.strip().lower()
        if key in seen and seen[key] != value and any(w in seen[key] + value for w in ("pos", "neg", "+", "-")):
            conflicts.append(f"biomarker {biomarker.name}: '{seen[key]}' vs '{value}'")
        seen.setdefault(key, value)
    if case.stage:
        field_stage = STAGE_TEXT.search(f"stage {case.stage}") if not case.stage.lower().startswith("stage") else STAGE_TEXT.search(case.stage)
        free_text = case.patient_context.summary or ""
        text_stages = {m.group(1).lower() for m in STAGE_TEXT.finditer(free_text)}
        if field_stage and text_stages and field_stage.group(1).lower() not in text_stages:
            conflicts.append(f"stage field '{case.stage}' vs text stage(s) {sorted(text_stages)}")
    if case.patient_context.performance_status and ps is not None:
        text_hit = PS_PATTERN.search(case.patient_context.summary or "")
        if text_hit and int(text_hit.group(1)) != ps:
            conflicts.append(f"performance status field '{case.patient_context.performance_status}' vs text '{text_hit.group(0)}'")
    return conflicts


def _evidence_needs(case: CaseDossier, profile: CaseProfile) -> list[EvidenceNeed]:
    cancer = (case.cancer_type or case.domain).replace("_", " ")
    stage = case.stage or "stage not reported"
    markers = " ".join(f"{b.name} {b.value}" for b in case.biomarkers[:4])
    needs = [
        EvidenceNeed(need_id="tx_first_line", role="treatment", critical=True, weight=1.0, source_types=["guideline"],
                     description=f"Guideline recommended treatment for {cancer}, {stage}",
                     query=f"recommended treatment {cancer} {stage} {markers} {case.line_of_therapy or 'first-line'}".strip()),
        EvidenceNeed(need_id="dx_staging", role="diagnostic", weight=0.8, source_types=["guideline", "literature"],
                     description=f"Staging and diagnostic work-up for {cancer}",
                     query=f"staging diagnostic work-up biomarker testing {cancer} {case.pathology_summary or ''}".strip()),
        EvidenceNeed(need_id="mon_surveillance", role="monitoring", weight=0.6, source_types=["guideline", "literature"],
                     description=f"Surveillance interval and response assessment for {cancer}",
                     query=f"follow-up surveillance interval response assessment imaging {cancer} {stage}"),
    ]
    for drug in sorted(set(profile.current_drugs) | set(profile.drugs_mentioned))[:6]:
        needs.append(EvidenceNeed(need_id=f"sf_label_{drug}", role="safety", critical=True, weight=1.0, source_types=["drug_label"],
                                  concept=drug, description=f"Label contraindications and warnings for {drug.replace('_', ' ')}",
                                  query=f"{drug.replace('_', ' ')} contraindications warnings drug interactions"))
    organ = [c for c in profile.conditions if c in RISK_CONDITIONS]
    if organ:
        needs.append(EvidenceNeed(need_id="sf_conditions", role="safety", critical=True, weight=1.0, source_types=["drug_label", "guideline"],
                                  description=f"Dose modification and contraindications with {', '.join(organ[:4])}",
                                  query=f"contraindicated dose modification {' '.join(c.replace('_', ' ') for c in organ[:4])} {cancer}"))
    return needs


def build_profile(case: CaseDossier, lexicon: Lexicon, red_flag_config: dict[str, Any]) -> CaseProfile:
    text = dossier_text(case)
    facts: list[ExtractedFact] = []

    def add(field: str, value: str, quote: str, source: str = "structured") -> None:
        if verify_quote(quote, text):  # A fact without a verbatim quote is rejected.
            facts.append(ExtractedFact(field=field, value=value, quote=quote.strip(), source=source))

    if case.stage:
        add("stage", case.stage, f"stage: {case.stage}")
    if case.pathology_summary:
        add("pathology", case.pathology_summary, f"pathology_summary: {case.pathology_summary}")
    for key, value in case.organ_function.items():
        add(f"organ_function.{key}", value, f"organ_function.{key}: {value}")
    for biomarker in case.biomarkers:
        add(f"biomarker.{biomarker.name}", biomarker.value, f"biomarker: {biomarker.name} {biomarker.value}")
    ps, ps_quote = _performance_status(case, text)
    if ps is not None and ps_quote:
        add("performance_status", str(ps), ps_quote, "lexicon")

    conditions, negated = lexicon.find_conditions(text)
    conditions.update(_numeric_conditions(case, text))
    if ps is not None and ps >= 3:
        conditions.setdefault("ecog_3_4", ps_quote or "")
    elif ps is not None:
        conditions.pop("ecog_3_4", None)  # The parsed score is authoritative over a loose text match.
    organ_known = bool(case.organ_function) or bool(ORGAN_TEXT.search(text))
    if not organ_known:
        conditions["organ_function_unknown"] = "organ function not reported in dossier"
    for condition, quote in list(conditions.items()):
        if condition == "organ_function_unknown":
            continue
        if verify_quote(quote, text):
            facts.append(ExtractedFact(field=f"condition.{condition}", value="present", quote=quote.strip(), source="lexicon"))
        else:
            conditions.pop(condition)

    critical_missing = []
    if not case.stage and not STAGE_TEXT.search(text):
        critical_missing.append("stage")
    if not case.pathology_summary:
        critical_missing.append("pathology")
    if not organ_known:
        critical_missing.append("organ_function")
    if ps is None:
        critical_missing.append("performance_status")

    mentioned = lexicon.match(text)
    current_text = " ".join([case.patient_context.summary or "", *case.comorbidities, *case.monitoring_context.values()])
    current = [c for c in lexicon.match(current_text).concepts if c in lexicon.drug_ids]
    drugs = [c for c in mentioned.concepts if c in lexicon.drug_ids]

    flags: list[RedFlag] = []
    for flag, members in red_flag_config.get("flags", {}).items():
        for member in members:
            if member in conditions:
                flags.append(RedFlag(flag=flag, condition=member, quote=conditions[member]))
                break
    age = case.patient_context.age
    if age is not None:
        if age < red_flag_config.get("age_under", 18):
            flags.append(RedFlag(flag="age_under_18", condition="age", quote=f"age: {age}"))
        elif age >= red_flag_config.get("age_at_least", 80):
            flags.append(RedFlag(flag="age_80_plus", condition="age", quote=f"age: {age}"))

    profile = CaseProfile(
        case_id=case.case_id,
        cancer_type=case.cancer_type,
        task_type=case.task_type,
        age=age,
        facts=facts,
        conditions=conditions,
        negated_conditions={k: v for k, v in negated.items() if k not in conditions},
        drugs_mentioned=drugs,
        current_drugs=current,
        critical_missing=critical_missing,
        missing_items=[m for m in case.missing_data if m.strip()],
        conflicts=_conflicts(case, text, ps),
        red_flags=flags,
        risk_terms=sorted(c for c in conditions if c in RISK_CONDITIONS or c.startswith("hypersensitivity:")),
        lesion_count=len(case.lesions),
        biomarker_count=len(case.biomarkers),
        prior_lines=_prior_lines(case),
        comorbidity_count=len([c for c in case.comorbidities if c.strip()]),
        question_topics=[topic for topic, pattern in TOPIC_PATTERNS.items() if pattern.search(case.question)],
    )
    profile.evidence_needs = _evidence_needs(case, profile)
    return profile


def merge_llm_facts(profile: CaseProfile, case: CaseDossier, proposed: list[dict[str, Any]]) -> tuple[CaseProfile, list[dict[str, Any]]]:
    """Accept LLM-extracted gap facts only when their quote is a verbatim dossier substring. Returns rejects."""
    text = dossier_text(case)
    rejected: list[dict[str, Any]] = []
    updated = profile.model_copy(deep=True)
    for item in proposed:
        field, value, quote = str(item.get("field", "")), str(item.get("value", "")), str(item.get("quote", ""))
        if not field or not value or not verify_quote(quote, text):
            rejected.append(item)
            continue
        updated.facts.append(ExtractedFact(field=field, value=value, quote=quote.strip(), source="llm"))
        gap = field.split(".")[0]
        if gap in updated.critical_missing:
            updated.critical_missing.remove(gap)
    return updated, rejected


def load_red_flags(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
