from __future__ import annotations

import hashlib
import json
import logging
import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import RoleName, SPECIALIST_ROLES


def load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines into the environment. Values already set in the environment win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.split(" #")[0].strip().strip("\"'"))


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key_env: str | None = None
    api_key: str | None = Field(default=None, repr=False)  # Never printed in logs or test failures.
    base_url: str
    model_name: str
    temperature: float | None = None
    seed: int | None = None
    # Hard completion cap per call (finding F11). None keeps the baseline's uncapped behaviour.
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float | None = Field(default=None, gt=0)
    # Attempts made by OpenAIChatProvider, each one recorded. The baseline used three.
    max_attempts: int = Field(default=3, ge=1)
    # Retries inside the OpenAI SDK are invisible to attempt accounting. None keeps the SDK default (2);
    # set 0 to make every HTTP request an AttemptRecord.
    sdk_max_retries: int | None = Field(default=None, ge=0)
    tier: Literal[1, 2] = 2
    # True for endpoints that run on this machine (Ollama). Calls to non-local endpoints are logged as egress.
    local: bool = False

    @model_validator(mode="after")
    def resolve_api_key(self) -> "LLMConfig":
        if self.api_key is None and self.api_key_env:
            self.api_key = os.getenv(self.api_key_env)
        return self


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_llm: str
    artifacts_dir: str = "artifacts"
    evolution_state_path: str = "artifacts/evolution_state.json"


class RoleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm: str
    weight: float | None = Field(default=None, gt=0.0)


class AgentsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parallel: bool = True
    roles: dict[RoleName, RoleConfig]

    @model_validator(mode="after")
    def ensure_required_roles(self) -> "AgentsConfig":
        required: set[RoleName] = {"diagnostic", "treatment", "safety", "monitoring", "coordinator"}
        missing = required.difference(self.roles)
        if missing:
            missing_list = ", ".join(sorted(missing))
            raise ValueError(f"Missing agent role configuration: {missing_list}")
        for role in SPECIALIST_ROLES:
            if self.roles[role].weight is None:
                raise ValueError(f"Agent role '{role}' must define a positive weight.")
        if self.roles["coordinator"].weight is not None:
            raise ValueError("Coordinator role must not define a weight; only specialist agents are weighted.")
        return self


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enable_llm_judge: bool = False
    enable_bertscore: bool = False
    judge_llm: str | None = None
    bertscore_model_type: str = "distilbert-base-uncased"
    bertscore_lang: str = "en"


class EvolutionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_weight_delta: float = 0.15
    weight_step: float = 0.05
    max_history: int = 200
    # Frozen state is never updated: required while the calibration or test split runs (blueprint A11).
    frozen: bool = False
    # "legacy" reproduces the baseline (weights only rise, capped). "bidirectional" also decays weights
    # back toward their configured value when no gap tag names the role (finding F18).
    update_rule: Literal["legacy", "bidirectional"] = "legacy"
    decay: float = Field(default=0.02, ge=0.0, le=1.0)
    # Roles whose weight evolution may never change. Adaptive mode always adds "safety" (invariant I12).
    protected_roles: list[RoleName] = Field(default_factory=list)


class RetrievalConfig(BaseModel):
    """Paper defaults: hybrid retrieval weighted 0.8 semantic, 0.2 keyword."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    kb_dir: str = "data/kb"
    embedding_model: str = "BAAI/bge-m3"
    dense_weight: float = 0.8
    sparse_weight: float = 0.2
    top_k: int = 5
    max_top_k: int = 9


class OrchestrationConfig(BaseModel):
    """Selects the execution path. Every switch here is one ablation in the evaluation."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["fixed", "adaptive"] = "fixed"
    guardrail: Literal["legacy_string", "structured"] = "legacy_string"
    handoff: Literal["full", "compact"] = "full"
    team: Literal["adaptive", "full"] = "adaptive"
    plan_aware: bool = True
    retrieval: Literal["per_role", "adaptive"] = "adaptive"
    gate: Literal["four_condition", "safety_only"] = "four_condition"
    remediation: bool = True
    max_rounds: int = Field(default=2, ge=1, le=6)
    # "always": an LLM Safety review of every final plan. "if_changed": the review is skipped when a deterministic
    # check shows the Coordinator left the clinical content Safety already reviewed unchanged (deviation D31).
    release_review: Literal["always", "if_changed"] = "always"
    # "rewrite": the Coordinator writes the final plan as text. "select": it picks handoff actions by action_id and the
    # code reuses the wording Safety reviewed, so only a real change of content needs a new review (deviation D36).
    coordinator_plan: Literal["rewrite", "select"] = "rewrite"
    tier2: str | None = None  # Defaults to runtime.default_llm.
    tier1: str | None = None
    cascade: bool = False  # Tier 1 routing stays off until its pilot passes (blueprint A5).
    privacy_mode: bool = False
    audit_dir: str = "artifacts/adaptive/audit"


class BudgetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tokens_per_case: int = Field(default=80000, gt=0)  # Decision 2026-11-08: 80000 after live runs (blueprint: 60000).
    rpm: float = Field(default=38.0, gt=0)
    deadline_seconds: float = Field(default=1800.0, gt=0)
    max_parallel: int = Field(default=3, ge=1)
    vram_floor_mb: int = 1500
    ram_floor_mb: int = 2000
    # chars / 3.3: on 69 live Adaptive-L attempts this over-estimated every reported prompt (smallest margin 4.5%,
    # median 18%). chars / 3 over-estimated by 15-49% and forced needless reservation growth (2026-11-08).
    chars_per_token: float = Field(default=3.3, gt=0)
    prompt_overhead_tokens: int = 64
    # Completion caps (measured q99 of 252 runs, blueprint 5.2). Re-measure for Tier 1.
    max_tokens: dict[str, int] = Field(
        default_factory=lambda: {
            "profiler": 2000,
            "diagnostic": 7000,
            "treatment": 8300,
            "safety": 7600,
            "monitoring": 6900,
            "coordinator": 11600,
            "coordinator_full": 11600,
            # Barrier-3 review: the measured Safety q99. A 4000 cap truncated every release review in the first
            # live runs (2026-11-08), and truncation is a charged failure that can defer the case.
            "safety_release": 7600,
            "support_check": 5000,  # 4,000 truncated once in the live runs
            "reconsult": 6000,
        }
    )
    # Prompt-token estimates for the reserve before a prompt exists (blueprint A4 Task.prompt_est), on the scale of the
    # dispatch-time estimator (chars / chars_per_token). Set from the largest prompts measured in the first live
    # Adaptive-L runs (2026-11-08, 69 attempts) times the estimator's ~1.2 margin. A real prompt above its
    # estimate grows the reservation at dispatch, or defers the case.
    prompt_est: dict[str, int] = Field(
        default_factory=lambda: {
            "profiler": 3000,
            "diagnostic": 4000,  # measured max 2,955
            "treatment": 6000,  # measured max 4,715
            "safety": 6500,  # measured max 5,029 (plan-aware review)
            "monitoring": 6000,  # measured max 4,855
            "coordinator": 12000,  # compact handoff; measured max 9,659
            "coordinator_full": 21000,  # full handoff (archived q99 19,956)
            "safety_release": 8500,  # measured max 6,915
            # Compact pair format (D32): live pair sets rebuilt in it need at most about 4,000. Was 6,000.
            "support_check": 4500,
            "reconsult": 6000,
        }
    )
    est_seconds: dict[str, float] = Field(
        default_factory=lambda: {
            "profile": 1.0,
            "retrieve": 5.0,
            "constraints": 1.0,
            "diagnostic": 120.0,
            "treatment": 150.0,
            "safety": 140.0,
            "monitoring": 120.0,
            "coordinator": 200.0,
            "release": 1.0,
        }
    )


class GateLevel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float = Field(ge=0.0, le=1.0)
    agreement: float = Field(ge=0.0, le=1.0)
    evidence: float = Field(ge=0.0, le=1.0)


class GateConfig(BaseModel):
    """Risk-adaptive thresholds (RAT). Placeholders until fitted on the calibration split, then frozen."""

    model_config = ConfigDict(extra="forbid")

    low: GateLevel = Field(default_factory=lambda: GateLevel(confidence=0.50, agreement=0.40, evidence=0.60))
    medium: GateLevel = Field(default_factory=lambda: GateLevel(confidence=0.60, agreement=0.50, evidence=0.75))
    high: GateLevel = Field(default_factory=lambda: GateLevel(confidence=0.70, agreement=0.60, evidence=0.90))
    calibration_path: str | None = None  # JSON written by scripts/fit_calibration.py.
    frozen: bool = False
    # Pre-registration decision (2026-11-08): text matching, the blueprint Appendix A definition. On the
    # calibration split it discriminated (AUROC 0.63) where the A9 concept version did not (0.49). The agreement
    # threshold t is the PPT's disagreement bound: D = 1 - agreement <= delta, with delta = 1 - t.
    agreement_method: Literal["text", "concept"] = "text"

    @model_validator(mode="after")
    def thresholds_rise_with_risk(self) -> "GateConfig":
        for name in ("confidence", "agreement", "evidence"):
            low, medium, high = (getattr(level, name) for level in (self.low, self.medium, self.high))
            if not low <= medium <= high:
                raise ValueError(f"Gate threshold '{name}' must not fall as risk rises: {low}, {medium}, {high}")
        return self

    def for_level(self, level: str) -> GateLevel:
        return {"low": self.low, "medium": self.medium, "high": self.high}[level]


class ScoringConfig(BaseModel):
    """A2 weights and pathway cut-offs (blueprint Section 4). Starting values; never tuned to judge scores."""

    model_config = ConfigDict(extra="forbid")

    complexity_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "lesions": 0.25,
            "biomarkers": 0.20,
            "prior_lines": 0.25,
            "comorbidities": 0.15,
            "stage_absent": 0.15,
        }
    )
    risk_weights: dict[str, float] = Field(
        default_factory=lambda: {"risk_terms": 0.25, "age_70_plus": 0.25, "comorbidities_3_plus": 0.20}
    )
    uncertainty_weights: dict[str, float] = Field(
        default_factory=lambda: {"critical_missing": 0.6, "missing_items": 0.4}
    )
    full_risk: float = 0.5
    standard_complexity: float = 0.3
    standard_risk: float = 0.25
    standard_uncertainty: float = 0.75
    medium_risk: float = 0.25  # Risk-level boundaries used by the gate and the router.
    high_risk: float = 0.5


class EvidenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tau: float = 0.55  # Raw dense cosine for "on topic". Placeholder: set from ~50 hand-labelled pairs.
    depth: dict[str, int] = Field(default_factory=lambda: {"low": 3, "medium": 5, "high": 7})
    max_depth: int = 9
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    max_rounds: int = Field(default=3, ge=1)
    min_gain: float = 0.02
    render_chars: int = 900
    coordinator_render_chars: int = 600
    support_check: Literal["llm", "lexical"] = "llm"
    plan_gap: bool = True  # Search again from Treatment's actual actions. Off only in the no_plan_gap ablation.
    release_render_chars: int = 500  # Evidence text per atom in the short release review (deviation D37).
    kb_dir: str | None = None  # Defaults to retrieval.kb_dir.


class ProfilerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm_extraction: bool = False  # Gap extraction by LLM; every value needs a verbatim quote from the dossier.


class RulesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules_path: str = "data/rules/safety_rules.json"
    lexicon_path: str = "data/rules/lexicon.json"
    red_flags_path: str = "data/rules/red_flags.json"


class BaselinesConfig(BaseModel):
    """Settings of the comparison systems (evomdt/baselines/). Protocol sizes follow the authors' code; the SCRA values
    follow the conference paper, except the two it does not publish (weights and complexity range)."""

    model_config = ConfigDict(extra="forbid")

    medagents_experts: int = Field(default=5, ge=1)
    medagents_vote_rounds: int = Field(default=3, ge=1)
    mdagents_experts: int = Field(default=5, ge=1)
    mdagents_rounds: int = Field(default=5, ge=1)
    mdagents_turns: int = Field(default=5, ge=1)
    mdagents_teams: int = Field(default=3, ge=1)
    mdagents_team_size: int = Field(default=3, ge=1)
    tao_tier1_agents: int = Field(default=3, ge=1)
    tao_max_turns: int = Field(default=3, ge=0)
    scra_low: float = Field(default=0.30, ge=0, le=1)
    scra_high: float = Field(default=0.60, ge=0, le=1)
    scra_risk: float = Field(default=0.30, ge=0, le=1)
    scra_confidence: float = Field(default=0.55, ge=0, le=1)
    scra_disagreement: float = Field(default=0.50, ge=0, le=1)
    scra_weights: tuple[float, float, float] = (0.3, 0.5, 0.2)  # Semantic, risk, implementation. Not in the paper.
    scra_complexity_range: tuple[float, float] = (0.0375, 0.8875)  # Raw complexity over the 148 calibration dossiers.

    @model_validator(mode="after")
    def scra_values_are_ordered(self) -> "BaselinesConfig":
        if not self.scra_low <= self.scra_high or not self.scra_complexity_range[0] < self.scra_complexity_range[1]:
            raise ValueError("SCRA needs scra_low <= scra_high and an increasing scra_complexity_range")
        return self


class CacheConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    directory: str = "artifacts/llm_cache"


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm_registry: dict[str, LLMConfig]
    runtime: RuntimeConfig
    agents: AgentsConfig
    evaluation: EvaluationConfig
    evolution: EvolutionConfig
    logging: LoggingConfig
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    orchestration: OrchestrationConfig = Field(default_factory=OrchestrationConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    profiler: ProfilerConfig = Field(default_factory=ProfilerConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    baselines: BaselinesConfig = Field(default_factory=BaselinesConfig)

    @model_validator(mode="after")
    def adaptive_mode_protects_safety(self) -> "AppConfig":
        if self.orchestration.mode == "adaptive" and "safety" not in self.evolution.protected_roles:
            self.evolution.protected_roles.append("safety")
        return self

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        config_path = Path(path)
        load_env_file(config_path.resolve().parent / ".env")
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
        return cls(
            llm_registry=raw.get("llm", {}),
            runtime=raw.get("runtime", {}),
            agents=raw.get("agents", {}),
            evaluation=raw.get("evaluation", {}),
            evolution=raw.get("evolution", {}),
            logging=raw.get("logging", {}),
            retrieval=raw.get("retrieval", {}),
            orchestration=raw.get("orchestration", {}),
            budget=raw.get("budget", {}),
            gate=raw.get("gate", {}),
            scoring=raw.get("scoring", {}),
            evidence=raw.get("evidence", {}),
            profiler=raw.get("profiler", {}),
            rules=raw.get("rules", {}),
            cache=raw.get("cache", {}),
            baselines=raw.get("baselines", {}),
        )

    @property
    def tier2_key(self) -> str:
        return self.orchestration.tier2 or self.runtime.default_llm

    def config_hash(self) -> str:
        """Hash of every setting that changes behaviour. API keys are excluded."""
        payload = self.model_dump(mode="json")
        for entry in payload.get("llm_registry", {}).values():
            entry.pop("api_key", None)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def llm_for(self, key: str) -> LLMConfig:
        if key not in self.llm_registry:
            raise KeyError(f"Unknown LLM config key: {key}")
        return self.llm_registry[key]

    @property
    def artifacts_dir(self) -> Path:
        return Path(self.runtime.artifacts_dir)

    @property
    def evolution_state_path(self) -> Path:
        return Path(self.runtime.evolution_state_path)


def configure_logging(config: AppConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, config.logging.level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
