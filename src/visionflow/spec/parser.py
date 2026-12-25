"""Requirement parsing.

Two parsers share one schema:
  * rules - deterministic regex/keyword extraction (always available, fully testable)
  * llm   - optional, uses the Anthropic API when ANTHROPIC_API_KEY is set

In both cases `finalize()` (plain code, no LLM) decides what is missing and which
clarification questions to ask. Missing values are never invented.
"""

from __future__ import annotations

import json
import os
import re

from visionflow.config import llm_model
from visionflow.schemas import RequirementSpec, TaskType

DEFECT_VOCAB = {
    "scratch": "scratch",
    "scratches": "scratch",
    "rust": "rust",
    "crack": "crack",
    "cracks": "crack",
    "dent": "dent",
    "dents": "dent",
    "corrosion": "corrosion",
    "burr": "burr",
    "burrs": "burr",
    "stain": "stain",
    "stains": "stain",
    "chip": "chip",
    "chips": "chip",
    "pitting": "pitting",
    "deformation": "deformation",
    "missing hole": "missing_hole",
    "missing holes": "missing_hole",
    "missing component": "missing_component",
    "missing components": "missing_component",
    "crazing": "crazing",
    "inclusion": "inclusion",
    "inclusions": "inclusion",
}

HARDWARE_VOCAB = [
    "jetson",
    "raspberry pi",
    "industrial pc",
    "gpu",
    "cpu only",
    "camera",
    "edge device",
]
INTEGRATION_VOCAB = [
    "plc",
    "opc ua",
    "opc-ua",
    "modbus",
    "mes",
    "erp",
    "rest api",
    "api",
    "database",
]

_REQUIRED = {
    "product": "What product or component is being inspected?",
    "task": "What should the system do: detect defects, read text, count, or measure?",
    "defect_classes": "Which defect types must be detected?",
    "available_images": "How many images can you provide, and are there both good and defective samples?",
    "accuracy_target": "What accuracy or recall do you need (for example 95%)?",
    "max_false_reject_rate": "What false-rejection rate (good parts wrongly rejected) is acceptable?",
    "latency_ms": "How fast must each inspection be (for example under 200 ms)?",
    "hardware": "What hardware will run the system (camera, GPU, industrial PC, Jetson)?",
}


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_with_rules(text: str) -> RequirementSpec:
    low = text.lower()
    spec = RequirementSpec(source_text=text, parser="rules")

    m = re.search(
        r"(?:manufactur\w*|make|produce[sd]?|inspect\w*)\s+([a-z][a-z\- ]{2,60}?)"
        r"(?=[.,;]|\s+and\s|\s+i\s|\s+we\s|\s+that\s|$)",
        low,
    )
    if m:
        spec.product = m.group(1).strip()

    found: list[str] = []
    for phrase in sorted(DEFECT_VOCAB, key=len, reverse=True):
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            name = DEFECT_VOCAB[phrase]
            if name not in found:
                found.append(name)
    spec.defect_classes = found

    if re.search(r"\bocr\b|serial number|read (?:the )?(?:text|code|label)|expiry date", low):
        spec.task = TaskType.OCR
    elif re.search(r"\bcount(?:ing)?\b", low):
        spec.task = TaskType.COUNTING
    elif re.search(r"\bmeasur\w+|dimension|tolerance|gaug\w+", low):
        spec.task = TaskType.MEASUREMENT
    elif found or re.search(r"\bdefect\w*|\bdetect\w*", low):
        spec.task = TaskType.DEFECT_DETECTION
    elif re.search(r"\bclassif\w+|\bsort\w*", low):
        spec.task = TaskType.CLASSIFICATION

    m = re.search(r"(\d[\d,]*)\s*(?:\w+\s+)?(?:images|photos|pictures|samples)", low)
    if m:
        spec.available_images = int(_num(m.group(1)))

    m = re.search(r"(\d{2,3}(?:\.\d+)?)\s*%\s*(?:accuracy|recall|detection rate)", low)
    if m and _num(m.group(1)) <= 100:
        spec.accuracy_target = _num(m.group(1)) / 100

    m = re.search(r"false[- ]reject\w*[^0-9%]{0,40}(\d+(?:\.\d+)?)\s*%", low)
    if m and _num(m.group(1)) <= 100:
        spec.max_false_reject_rate = _num(m.group(1)) / 100

    m = re.search(
        r"(?:under|within|less than|below|<)\s*(\d+(?:\.\d+)?)\s*(ms|milliseconds?|seconds?|s)\b",
        low,
    )
    if m:
        value = _num(m.group(1))
        spec.latency_ms = value if m.group(2).startswith("m") else value * 1000

    spec.hardware = [h for h in HARDWARE_VOCAB if h in low]
    integrations = [i for i in INTEGRATION_VOCAB if re.search(rf"\b{re.escape(i)}\b", low)]
    spec.integrations = [i for i in integrations if not (i == "api" and "rest api" in integrations)]

    deliverables = []
    if "report" in low:
        deliverables.append("inspection report")
    if "dashboard" in low:
        deliverables.append("dashboard")
    if re.search(r"\bok\b.*\bng\b|good.*defective|pass.*fail", low):
        deliverables.append("OK/NG classification")
    spec.deliverables = deliverables

    return finalize(spec)


def finalize(spec: RequirementSpec) -> RequirementSpec:
    """Deterministically compute what is missing. Never invents values."""
    missing: list[str] = []
    for field in _REQUIRED:
        value = getattr(spec, field)
        empty = value is None or value == [] or (field == "task" and value == TaskType.UNKNOWN)
        if empty:
            missing.append(field)
    spec.missing = missing
    spec.clarification_questions = [_REQUIRED[f] for f in missing]
    return spec


_LLM_SYSTEM = (
    "You extract structured requirements for an industrial computer vision project. "
    "Return ONLY a JSON object. Use null (or an empty list) for anything the client did not "
    "state. NEVER guess or invent values. Fields: product, industry, task "
    "(defect_detection|classification|ocr|counting|measurement|unknown), defect_classes[], "
    "available_images (int), accuracy_target (0-1), max_false_reject_rate (0-1), latency_ms, "
    "hardware[], integrations[], deliverables[], assumptions[]."
)


def parse_with_llm(text: str) -> RequirementSpec:
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError('Install LLM support: pip install -e ".[llm]"') from exc

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=llm_model(),
        max_tokens=1000,
        system=_LLM_SYSTEM,
        messages=[{"role": "user", "content": text}],
    )
    raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    data = json.loads(raw)
    data.pop("missing", None)
    data.pop("clarification_questions", None)
    spec = RequirementSpec(**data, source_text=text, parser="llm")
    return finalize(spec)


def parse_requirements(text: str, use_llm: bool | None = None) -> RequirementSpec:
    """LLM parser if a key is configured (or forced), otherwise the rule-based parser."""
    if use_llm is None:
        use_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    return parse_with_llm(text) if use_llm else parse_with_rules(text)
