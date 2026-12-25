"""Turn a client RequirementSpec into measurable, traceable acceptance criteria.

Every criterion records which part of the client's request it came from. If the client never
stated a target, NO criterion is invented - it is listed under "unspecified targets" instead.
"""

from __future__ import annotations

from visionflow.models.bakeoff import find_ok_class, norm_name
from visionflow.schemas import Criterion, RequirementSpec


def _singular(name: str) -> str:
    n = norm_name(name)
    if len(n) <= 3:
        return n
    if n.endswith(("ches", "shes", "xes", "sses", "zes")):
        return n[:-2]  # scratches -> scratch, boxes -> box
    if n.endswith("s") and not n.endswith("ss"):
        return n[:-1]
    return n


def match_defect_class(defect: str, classes: list[str]) -> str | None:
    """Map a defect name from the spec (e.g. 'scratch') to a dataset class (e.g. 'Scratches')."""
    target = _singular(defect)
    for c in classes:
        if _singular(c) == target:
            return c
    return None


def derive_criteria(spec: RequirementSpec, classes: list[str]) -> tuple[list[Criterion], list[str]]:
    criteria: list[Criterion] = []
    unspecified: list[str] = []
    n = 0

    def add(**kw) -> None:
        nonlocal n
        n += 1
        criteria.append(Criterion(id=f"C{n}", **kw))

    # 1. defect coverage + per-defect recall
    for defect in spec.defect_classes:
        cls = match_defect_class(defect, classes)
        add(
            requirement_ref=f"defect_classes:{defect}",
            statement=f"The dataset contains enough '{defect}' examples to evaluate it.",
            metric=f"test_support[{cls or defect}]",
            operator=">=",
            threshold=5,
        )
        if spec.accuracy_target is not None:
            add(
                requirement_ref=f"defect_classes:{defect}+accuracy_target",
                statement=f"Detect '{defect}' with recall >= {spec.accuracy_target:.0%} on unseen images.",
                metric=f"recall[{cls or defect}]",
                operator=">=",
                threshold=spec.accuracy_target,
            )

    # 2. overall accuracy
    if spec.accuracy_target is not None:
        add(
            requirement_ref="accuracy_target",
            statement=f"Overall accuracy >= {spec.accuracy_target:.0%} on unseen test images.",
            metric="accuracy",
            operator=">=",
            threshold=spec.accuracy_target,
        )
    else:
        unspecified.append("accuracy_target")

    # 3. false rejection / false acceptance
    if spec.max_false_reject_rate is not None:
        add(
            requirement_ref="max_false_reject_rate",
            statement=f"False-rejection rate <= {spec.max_false_reject_rate:.1%} (good parts wrongly rejected).",
            metric="false_reject_rate",
            operator="<=",
            threshold=spec.max_false_reject_rate,
        )
    else:
        unspecified.append("max_false_reject_rate")

    # 4. latency
    if spec.latency_ms is not None:
        hw = ", ".join(spec.hardware) if spec.hardware else "unspecified hardware"
        add(
            requirement_ref="latency_ms",
            statement=f"p95 inference time <= {spec.latency_ms:g} ms per image (client hardware: {hw}).",
            metric="latency_p95_ms",
            operator="<=",
            threshold=spec.latency_ms,
        )
    else:
        unspecified.append("latency_ms")

    # 5. deliverables
    for d in spec.deliverables:
        key = d.lower()
        if "ok/ng" in key:
            add(
                requirement_ref="deliverables:OK/NG classification",
                statement="The system classifies each part as OK or NG.",
                metric="has_ok_class",
                operator="exists",
            )
        elif "report" in key:
            add(
                requirement_ref="deliverables:inspection report",
                statement="An inspection/acceptance report is delivered.",
                metric="report_generated",
                operator="exists",
            )
        elif "dashboard" in key:
            add(
                requirement_ref="deliverables:dashboard",
                statement="An inspection dashboard is delivered.",
                metric="dashboard_built",
                operator="exists",
            )

    # 6. integrations and hardware are never verifiable from a data-only test
    for integ in spec.integrations:
        add(
            requirement_ref=f"integrations:{integ}",
            statement=f"Integrates with {integ.upper()}.",
            metric="integration_tested",
            operator="exists",
        )

    if not spec.defect_classes:
        unspecified.append("defect_classes")
    if find_ok_class(classes) is None and spec.max_false_reject_rate is not None:
        pass  # handled at evaluation time as UNVERIFIED, with the reason
    return criteria, unspecified
