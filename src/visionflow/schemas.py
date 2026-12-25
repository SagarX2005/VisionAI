"""Shared Pydantic contracts. Everything downstream depends on these."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    DEFECT_DETECTION = "defect_detection"
    CLASSIFICATION = "classification"
    OCR = "ocr"
    COUNTING = "counting"
    MEASUREMENT = "measurement"
    UNKNOWN = "unknown"


class RequirementSpec(BaseModel):
    """Structured client requirements. Unknown values stay None - never invented."""

    product: str | None = None
    industry: str | None = None
    task: TaskType = TaskType.UNKNOWN
    defect_classes: list[str] = Field(default_factory=list)
    available_images: int | None = None
    accuracy_target: float | None = Field(default=None, ge=0, le=1)
    max_false_reject_rate: float | None = Field(default=None, ge=0, le=1)
    latency_ms: float | None = Field(default=None, gt=0)
    hardware: list[str] = Field(default_factory=list)
    integrations: list[str] = Field(default_factory=list)
    deliverables: list[str] = Field(default_factory=list)
    # Filled deterministically by spec.finalize(), never by an LLM.
    missing: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    source_text: str = ""
    parser: str = "rules"


class ImageRecord(BaseModel):
    path: str
    label: str
    split: str | None = None


class IntegrityIssue(BaseModel):
    path: str
    issue: str  # corrupt | too_small | very_dark | very_bright | flat_or_blank
    detail: str = ""


class QualityStats(BaseModel):
    n_checked: int
    n_corrupt: int
    n_issues: int
    distinct_sizes: int
    most_common_size: str | None
    median_sharpness: float | None
    median_brightness: float | None


class DuplicateGroup(BaseModel):
    kind: str  # exact | near
    members: list[str]
    labels: list[str]
    splits: list[str | None]


class ClassBalance(BaseModel):
    counts: dict[str, int]
    imbalance_ratio: float | None
    below_recommended: dict[str, int]  # class -> extra images suggested (heuristic)
    min_per_class_used: int


class LabelSuspect(BaseModel):
    path: str
    given_label: str
    predicted_label: str
    quality_score: float  # 0..1, lower = more suspicious
    rank: int


class MislabelResult(BaseModel):
    ran: bool
    note: str = ""
    feature_extractor: str = ""
    suspects: list[LabelSuspect] = Field(default_factory=list)


class Readiness(BaseModel):
    verdict: str  # ready | ready_with_warnings | not_ready
    blockers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Readiness is a data-quality check, not a prediction of model accuracy. "
        "Mislabel suspects are candidates for human review, not proven errors."
    )


class DatasetReport(BaseModel):
    n_images: int
    n_classes: int
    splits_present: list[str]
    quality: QualityStats
    integrity_issues: list[IntegrityIssue]
    exact_duplicate_groups: list[DuplicateGroup]
    near_duplicate_groups: list[DuplicateGroup]
    leakage_groups: list[DuplicateGroup]
    label_conflict_groups: list[DuplicateGroup]
    balance: ClassBalance
    mislabel: MislabelResult
    readiness: Readiness


# ---------------------------------------------------------------- Phase 1B contracts


class ClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class EvalMetrics(BaseModel):
    n: int
    accuracy: float
    macro_f1: float
    macro_roc_auc: float | None = None
    per_class: dict[str, ClassMetrics]
    classes: list[str]
    confusion_matrix: list[list[int]]  # rows = true, cols = predicted
    ok_class: str | None = None
    false_reject_rate: float | None = None  # good parts wrongly rejected
    false_accept_rate: float | None = None  # defective parts wrongly passed
    n_ok: int = 0
    n_defective: int = 0


class LatencyStats(BaseModel):
    p50_ms: float
    p95_ms: float
    n: int
    measured_on: str  # where it was measured - NOT necessarily the target hardware


class CandidateResult(BaseModel):
    name: str
    feature_extractor: str
    classifier: str
    val_macro_f1: float
    val_accuracy: float
    train_seconds: float
    error: str | None = None


class SplitInfo(BaseModel):
    method: str  # provided | group_stratified
    seed: int
    counts: dict[str, int]  # split -> n images
    classes_missing_in_test: list[str] = Field(default_factory=list)


class BakeoffResult(BaseModel):
    winner: str | None
    candidates: list[CandidateResult]
    split: SplitInfo
    test_metrics: EvalMetrics | None = None
    latency: LatencyStats | None = None
    dataset_fingerprint: str = ""
    library_versions: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class CriterionStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    UNVERIFIED = "unverified"


class Criterion(BaseModel):
    id: str
    requirement_ref: str  # which part of the client spec this traces back to
    statement: str
    metric: str
    operator: str  # >= | <= | exists
    threshold: float | None = None
    status: CriterionStatus = CriterionStatus.UNVERIFIED
    measured: float | None = None
    reason: str = ""  # why it passed / failed / could not be verified
    ci95: tuple[float, float] | None = None


class AcceptanceReport(BaseModel):
    overall: str  # accepted | failed | incomplete
    criteria: list[Criterion]
    unspecified_targets: list[str]  # things the client never specified -> no test was invented
    counts: dict[str, int]
    model_name: str | None = None
    test_set_size: int = 0
    disclaimer: str = (
        "Results are measured on a held-out test split of the client's own data. They do not guarantee "
        "performance under different lighting, cameras or production conditions."
    )


class StepRecord(BaseModel):
    name: str
    status: str  # ok | failed | skipped
    seconds: float = 0.0
    detail: str = ""


class RunManifest(BaseModel):
    status: str  # delivered_for_review | blocked | failed
    steps: list[StepRecord] = Field(default_factory=list)
    dataset_verdict: str | None = None
    winner: str | None = None
    acceptance_overall: str | None = None
    app_dir: str | None = None
    app_zip: str | None = None
    app_tests: dict = Field(default_factory=dict)
    blocked_reason: list[str] = Field(default_factory=list)
    error: str | None = None
    created_at: str = ""
