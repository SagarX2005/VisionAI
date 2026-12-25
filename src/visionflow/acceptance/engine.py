"""Evaluate acceptance criteria against measured bake-off results.

Statuses:
  passed      - measured evidence meets the threshold
  failed      - measured evidence misses the threshold
  unverified  - there is not enough evidence to decide (never silently passed)
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from visionflow.acceptance.criteria import derive_criteria
from visionflow.schemas import (
    AcceptanceReport,
    BakeoffResult,
    Criterion,
    CriterionStatus,
    RequirementSpec,
)

MIN_TEST_SAMPLES = 30  # below this, overall rates are too noisy to certify
MIN_CLASS_SUPPORT = 5


def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def _decide(c: Criterion, measured: float) -> None:
    c.measured = round(measured, 4)
    ok = measured >= c.threshold if c.operator == ">=" else measured <= c.threshold
    c.status = CriterionStatus.PASSED if ok else CriterionStatus.FAILED


def _unverified(c: Criterion, reason: str) -> None:
    c.status = CriterionStatus.UNVERIFIED
    c.reason = reason


def evaluate_acceptance(
    spec: RequirementSpec,
    bakeoff: BakeoffResult,
    artifacts: dict[str, bool] | None = None,
) -> AcceptanceReport:
    artifacts = artifacts or {}
    m = bakeoff.test_metrics
    classes = m.classes if m else []
    criteria, unspecified = derive_criteria(spec, classes)

    for c in criteria:
        if m is None:
            _unverified(c, "No model was trained, so nothing could be measured.")
            continue

        if c.metric.startswith("test_support["):
            cls = c.metric[len("test_support[") : -1]
            support = m.per_class[cls].support if cls in m.per_class else 0
            c.measured = float(support)
            if cls not in m.per_class:
                _unverified(c, f"No class matching '{cls}' exists in the client's dataset.")
            elif support < MIN_CLASS_SUPPORT:
                _unverified(c, f"Only {support} test image(s) for '{cls}'; need at least {MIN_CLASS_SUPPORT}.")
            else:
                c.status = CriterionStatus.PASSED
                c.reason = f"{support} unseen test images available."

        elif c.metric.startswith("recall["):
            cls = c.metric[len("recall[") : -1]
            pc = m.per_class.get(cls)
            if pc is None:
                _unverified(c, f"No class matching '{cls}' in the dataset, so recall cannot be measured.")
            elif pc.support < MIN_CLASS_SUPPORT:
                _unverified(c, f"Only {pc.support} test image(s) for '{cls}'; too few for a reliable recall.")
            else:
                _decide(c, pc.recall)
                c.ci95 = wilson_interval(pc.recall * pc.support, pc.support)
                c.reason = f"{round(pc.recall * pc.support)}/{pc.support} test images found."

        elif c.metric == "accuracy":
            if m.n < MIN_TEST_SAMPLES:
                _unverified(c, f"Test set has {m.n} images; at least {MIN_TEST_SAMPLES} are needed to certify.")
            else:
                _decide(c, m.accuracy)
                c.ci95 = wilson_interval(m.accuracy * m.n, m.n)
                c.reason = f"Measured on {m.n} unseen test images."

        elif c.metric == "false_reject_rate":
            if m.ok_class is None:
                _unverified(c, "The dataset has no OK/good class, so false rejections cannot be measured.")
            elif m.n_ok < MIN_CLASS_SUPPORT or m.false_reject_rate is None:
                _unverified(c, f"Only {m.n_ok} OK test image(s); too few to estimate a rate.")
            else:
                _decide(c, m.false_reject_rate)
                c.ci95 = wilson_interval(m.false_reject_rate * m.n_ok, m.n_ok)
                c.reason = f"{round(m.false_reject_rate * m.n_ok)}/{m.n_ok} good parts wrongly rejected."

        elif c.metric == "latency_p95_ms":
            if bakeoff.latency is None:
                _unverified(c, "No latency measurement available.")
            else:
                _decide(c, bakeoff.latency.p95_ms)
                c.reason = f"Measured on {bakeoff.latency.measured_on}, NOT on the client's target hardware."
                if spec.hardware:
                    c.reason += f" Re-measure on: {', '.join(spec.hardware)}."

        elif c.metric == "has_ok_class":
            if m.ok_class:
                c.status, c.reason = CriterionStatus.PASSED, f"OK class found in data: '{m.ok_class}'."
            else:
                _unverified(c, "No OK/good class found in the dataset, so OK vs NG cannot be evaluated.")

        elif c.metric == "report_generated":
            if artifacts.get("report"):
                c.status, c.reason = CriterionStatus.PASSED, "Acceptance and dataset reports were generated."
            else:
                _unverified(c, "Report artifact not found.")

        elif c.metric == "dashboard_built":
            _unverified(c, "No dashboard is built in this phase.")

        elif c.metric == "integration_tested":
            _unverified(c, "Integrations (PLC/MES/etc.) need on-site testing; not covered by a data-only test.")

    counts = {s.value: sum(1 for c in criteria if c.status == s) for s in CriterionStatus}
    if counts["failed"]:
        overall = "failed"
    elif counts["unverified"] or not criteria:
        overall = "incomplete"
    else:
        overall = "accepted"
    return AcceptanceReport(
        overall=overall,
        criteria=criteria,
        unspecified_targets=unspecified,
        counts=counts,
        model_name=bakeoff.winner,
        test_set_size=m.n if m else 0,
    )


_ICON = {"passed": "PASS", "failed": "FAIL", "unverified": "UNVERIFIED"}


def render_acceptance_markdown(report: AcceptanceReport, bakeoff: BakeoffResult) -> str:
    r = report
    lines = [
        "# Acceptance report",
        "",
        f"**Overall: {r.overall.upper()}**  "
        f"(passed {r.counts['passed']}, failed {r.counts['failed']}, unverified {r.counts['unverified']})",
        "",
        f"Model: `{r.model_name}` - evaluated on {r.test_set_size} held-out test images.",
        "",
        "| ID | Requirement | Status | Measured | 95% CI | Evidence |",
        "|---|---|---|---|---|---|",
    ]
    for c in r.criteria:
        measured = "-" if c.measured is None else (f"{c.measured:g}")
        ci = "-" if not c.ci95 else f"{c.ci95[0]:.2f}-{c.ci95[1]:.2f}"
        status = _ICON[c.status.value]
        lines.append(
            f"| {c.id} | {c.statement} (from `{c.requirement_ref}`) | {status} | {measured} | {ci} | {c.reason} |"
        )
    if r.unspecified_targets:
        lines += [
            "",
            "## Targets the client has not specified",
            "No acceptance test was invented for these. Please provide them:",
            *[f"- {t}" for t in r.unspecified_targets],
        ]
    m = bakeoff.test_metrics
    if m:
        lines += [
            "",
            "## Per-class results",
            "",
            "| Class | Precision | Recall | F1 | Test images |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {c} | {v.precision:.2f} | {v.recall:.2f} | {v.f1:.2f} | {v.support} |" for c, v in m.per_class.items()
        ]
        if m.false_reject_rate is not None or m.false_accept_rate is not None:
            lines += ["", "## OK/NG rates"]
            if m.false_reject_rate is not None:
                lines.append(f"- False rejection (good parts rejected): {m.false_reject_rate:.1%} of {m.n_ok}")
            if m.false_accept_rate is not None:
                lines.append(
                    f"- False acceptance (defective parts passed): {m.false_accept_rate:.1%} of {m.n_defective}"
                )
    lines += [
        "",
        "## Model comparison (validation split)",
        "",
        "| Candidate | Macro-F1 | Accuracy | Train s |",
        "|---|---|---|---|",
    ]
    for c in bakeoff.candidates:
        extra = f" (failed: {c.error})" if c.error else ""
        lines.append(f"| {c.name}{extra} | {c.val_macro_f1:.3f} | {c.val_accuracy:.3f} | {c.train_seconds} |")
    lines += ["", f"_{r.disclaimer}_", ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def save_acceptance(report: AcceptanceReport, bakeoff: BakeoffResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "acceptance_report.json").write_text(report.model_dump_json(indent=2))
    (out_dir / "acceptance_report.md").write_text(render_acceptance_markdown(report, bakeoff))
    (out_dir / "bakeoff.json").write_text(bakeoff.model_dump_json(indent=2))
