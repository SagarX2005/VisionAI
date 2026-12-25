"""Assemble the dataset readiness report (deterministic rules, no LLM)."""

from __future__ import annotations

from pathlib import Path

from visionflow.datalab.balance import DEFAULT_MIN_PER_CLASS, class_balance
from visionflow.datalab.duplicates import find_duplicates
from visionflow.datalab.integrity import check_integrity
from visionflow.datalab.loader import load_dataset
from visionflow.datalab.mislabel import FeatureExtractor, find_label_suspects
from visionflow.schemas import (
    ClassBalance,
    DatasetReport,
    DuplicateGroup,
    IntegrityIssue,
    MislabelResult,
    QualityStats,
    Readiness,
)

BLOCKING_MIN_PER_CLASS = 10
IMBALANCE_WARN_RATIO = 3.0


def assess_readiness(
    balance: ClassBalance,
    quality: QualityStats,
    issues: list[IntegrityIssue],
    near: list[DuplicateGroup],
    leakage: list[DuplicateGroup],
    conflicts: list[DuplicateGroup],
    mislabel: MislabelResult,
) -> Readiness:
    blockers: list[str] = []
    warnings: list[str] = []

    if len(balance.counts) < 2:
        blockers.append("Fewer than 2 classes found.")
    tiny = [c for c, n in balance.counts.items() if n < BLOCKING_MIN_PER_CLASS]
    if tiny:
        blockers.append(f"Fewer than {BLOCKING_MIN_PER_CLASS} images in: {', '.join(tiny)}.")
    if leakage:
        blockers.append(f"{len(leakage)} duplicate group(s) span train/val/test splits (data leakage).")
    if conflicts:
        blockers.append(f"{len(conflicts)} duplicate group(s) carry conflicting labels.")

    small = [c for c in balance.below_recommended if c not in tiny]
    if small:
        warnings.append(f"Below the {balance.min_per_class_used}-image rule of thumb: {', '.join(small)}.")
    if balance.imbalance_ratio and balance.imbalance_ratio > IMBALANCE_WARN_RATIO:
        warnings.append(f"Class imbalance ratio is {balance.imbalance_ratio}:1.")
    if quality.n_corrupt:
        warnings.append(f"{quality.n_corrupt} corrupt file(s) were excluded from analysis.")
    other = [i for i in issues if i.issue != "corrupt"]
    if other:
        warnings.append(f"{len(other)} image(s) with quality flags (tiny, dark, bright, or blank).")
    if quality.distinct_sizes > 1:
        warnings.append(f"{quality.distinct_sizes} different image sizes - resizing policy needed.")
    if near:
        warnings.append(f"{len(near)} near-duplicate group(s); review before splitting data.")
    if mislabel.ran and mislabel.suspects:
        warnings.append(f"{len(mislabel.suspects)} label suspect(s) flagged for human review.")
    if not mislabel.ran:
        warnings.append(f"Mislabel check not run: {mislabel.note}")

    verdict = "not_ready" if blockers else ("ready_with_warnings" if warnings else "ready")
    return Readiness(verdict=verdict, blockers=blockers, warnings=warnings)


def analyze_dataset(
    root: str | Path,
    min_per_class: int = DEFAULT_MIN_PER_CLASS,
    near_distance: int = 3,
    extractor: FeatureExtractor | None = None,
) -> DatasetReport:
    records = load_dataset(root)
    issues, quality, corrupt = check_integrity(records)
    usable = [r for r in records if r.path not in corrupt]

    exact, near, leakage, conflicts = find_duplicates(usable, near_distance=near_distance)
    balance = class_balance(usable, min_per_class=min_per_class)
    mislabel = find_label_suspects(usable, extractor=extractor)
    readiness = assess_readiness(balance, quality, issues, near, leakage, conflicts, mislabel)

    return DatasetReport(
        n_images=len(usable),
        n_classes=len(balance.counts),
        splits_present=sorted({r.split for r in usable if r.split}),
        quality=quality,
        integrity_issues=issues,
        exact_duplicate_groups=exact,
        near_duplicate_groups=near,
        leakage_groups=leakage,
        label_conflict_groups=conflicts,
        balance=balance,
        mislabel=mislabel,
        readiness=readiness,
    )


def render_markdown(report: DatasetReport) -> str:
    r = report
    lines = [
        "# Dataset readiness report",
        "",
        f"**Verdict: {r.readiness.verdict.replace('_', ' ').upper()}**",
        "",
        f"- Images analysed: {r.n_images} across {r.n_classes} classes",
        f"- Splits present: {', '.join(r.splits_present) or 'none (single pool)'}",
        "",
    ]
    if r.readiness.blockers:
        lines += ["## Blockers", *[f"- {b}" for b in r.readiness.blockers], ""]
    if r.readiness.warnings:
        lines += ["## Warnings", *[f"- {w}" for w in r.readiness.warnings], ""]
    lines += ["## Class balance", "", "| Class | Images |", "|---|---|"]
    lines += [f"| {c} | {n} |" for c, n in r.balance.counts.items()]
    if r.balance.below_recommended:
        lines += [
            "",
            f"Suggested extra images (heuristic, target {r.balance.min_per_class_used}/class):",
        ]
        lines += [f"- {c}: +{n}" for c, n in r.balance.below_recommended.items()]
    lines += [
        "",
        "## Duplicates",
        f"- Exact duplicate groups: {len(r.exact_duplicate_groups)}",
        f"- Near-duplicate groups: {len(r.near_duplicate_groups)}",
        f"- Train/val/test leakage groups: {len(r.leakage_groups)}",
        f"- Conflicting-label groups: {len(r.label_conflict_groups)}",
        "",
        "## Label suspects",
        r.mislabel.note,
        "",
    ]
    if r.mislabel.suspects:
        lines += ["| Rank | File | Given | Model thinks | Quality |", "|---|---|---|---|---|"]
        lines += [
            f"| {s.rank} | {Path(s.path).name} | {s.given_label} | {s.predicted_label} | {s.quality_score} |"
            for s in r.mislabel.suspects[:25]
        ]
    lines += ["", f"_{r.readiness.disclaimer}_", ""]
    return "\n".join(lines)
