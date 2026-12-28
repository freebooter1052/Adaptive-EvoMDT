"""Shared offline fixtures for the adaptive engine: config, a small KB with fixed embeddings, cases."""
from __future__ import annotations

import json

import numpy as np

from evomdt.config import AppConfig, RetrievalConfig
from evomdt.models import CaseDossier, PatientContext
from evomdt.orchestration.engine import AdaptiveEvoMDT
from evomdt.orchestration.mock_backend import MockScenario, MockServer, mock_provider_factory
from evomdt.retrieval import KnowledgeBase

ATOMS = [
    ("E00000001", "lymphoma_guideline", "guideline", "lymphoma", "R-CHOP every 21 days for six cycles is recommended first-line therapy for diffuse large B-cell lymphoma with rituximab cyclophosphamide doxorubicin vincristine prednisone.", [0.8, 0.6, 0.0, 0.0]),
    ("E00000002", "label_rituximab", "drug_label", "pan", "Screen all patients for HBV infection before treatment initiation, and monitor patients during and after treatment with rituximab.", [0.6, 0.8, 0.0, 0.0]),
    ("E00000003", "label_doxorubicin", "drug_label", "pan", "Doxorubicin is contraindicated in severe hepatic impairment and severe myocardial insufficiency. Evaluate left ventricular function before doxorubicin.", [0.7, 0.0, 0.7, 0.14]),
    ("E00000004", "lymphoma_followup", "guideline", "lymphoma", "Follow-up with CBC and clinical review before each cycle and PET-CT response assessment after treatment for lymphoma.", [0.6, 0.0, 0.8, 0.0]),
    ("E00000005", "lymphoma_staging", "guideline", "lymphoma", "Staging of lymphoma uses PET-CT and the Lugano classification; bone marrow biopsy in selected patients.", [0.6, 0.0, 0.0, 0.8]),
    ("E00000006", "label_brentuximab_vedotin", "drug_label", "pan", "ADCETRIS is contraindicated with concomitant bleomycin due to pulmonary toxicity. Brentuximab vedotin indications and usage include classical Hodgkin lymphoma.", [0.0, 0.6, 0.8, 0.0]),
    ("E00000007", "hodgkin_guideline", "guideline", "lymphoma", "ABVD or brentuximab vedotin with AVD (A+AVD) is recommended for advanced classical Hodgkin lymphoma.", [0.0, 0.8, 0.6, 0.0]),
]


class FixedEmbedder:
    """Every query embeds to the same vector, so raw cosines are fixed per atom (all above the default tau)."""

    def __init__(self, vector=(0.6, 0.6, 0.45, 0.28)):
        v = np.array(vector, dtype=np.float32)
        self.vector = v / np.linalg.norm(v)

    def encode(self, texts, batch_size=32):
        return np.tile(self.vector, (len(texts), 1))


def make_kb(tmp_path) -> KnowledgeBase:
    rows = []
    vectors = []
    for evidence_id, source_id, source_type, cancer, text, vector in ATOMS:
        rows.append({"evidence_id": evidence_id, "source_id": source_id, "title": source_id, "anchor": "p.1", "version": "test",
                     "year": 2025, "source_type": source_type, "cancer": cancer, "licence": "test", "evidence_grade": None, "text": text})
        v = np.array(vector, dtype=np.float32)
        vectors.append(v / np.linalg.norm(v))
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "atoms.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    np.save(kb_dir / "embeddings.npy", np.array(vectors, dtype=np.float32))
    (kb_dir / "kb_manifest.json").write_text(json.dumps({"atoms": len(rows)}), encoding="utf-8")
    return KnowledgeBase(RetrievalConfig(enabled=True, kb_dir=str(kb_dir)), embedder=FixedEmbedder())


def adaptive_config(base: AppConfig, tmp_path, **orchestration) -> AppConfig:
    config = base.model_copy(deep=True)
    config.orchestration.mode = "adaptive"
    config.orchestration.guardrail = "structured"
    config.orchestration.handoff = "compact"
    config.orchestration.audit_dir = str(tmp_path / "audit")
    for key, value in orchestration.items():
        setattr(config.orchestration, key, value)
    if "safety" not in config.evolution.protected_roles:
        config.evolution.protected_roles.append("safety")
    # Small mock prompts: thresholds set so a fully corroborated, supported plan can pass.
    config.budget.tokens_per_case = 200_000
    return config


def lymphoma_case(**overrides) -> CaseDossier:
    values = dict(
        case_id="mock-dlbcl-1",
        cancer_type="lymphoma",
        stage="Ann Arbor stage II",
        pathology_summary="Diffuse large B-cell lymphoma, CD20 positive",
        patient_context=PatientContext(age=58, sex="male", performance_status="ECOG 1", summary="58-year-old man with cervical lymphadenopathy."),
        organ_function={"creatinine": "0.9 mg/dL", "bilirubin": "0.7 mg/dL", "LVEF": "60%"},
        biomarkers=[{"name": "CD20", "value": "positive"}],
        question="Provide an MDT recommendation for initial management.",
    )
    values.update(overrides)
    return CaseDossier(**values)


def system(config: AppConfig, tmp_path, scenario: MockScenario | None = None, *, kb=True, seed: int = 7):
    server = MockServer(scenario or MockScenario(), seed=seed)
    knowledge_base = make_kb(tmp_path) if kb else None
    if not kb:
        config.retrieval.enabled = False
    return AdaptiveEvoMDT(config, provider_factory=mock_provider_factory(server), knowledge_base=knowledge_base), server
