from visionflow.schemas import TaskType
from visionflow.spec import parse_requirements, parse_with_rules

EXAMPLE = (
    "I manufacture metal bearings. I want an AI system that detects scratches, rust and "
    "missing components. I can provide 500 product images. The system should classify "
    "products as OK or NG and generate inspection reports."
)


def test_extracts_stated_values():
    s = parse_with_rules(EXAMPLE)
    assert s.product == "metal bearings"
    assert s.task == TaskType.DEFECT_DETECTION
    assert set(s.defect_classes) == {"scratch", "rust", "missing_component"}
    assert s.available_images == 500
    assert "inspection report" in s.deliverables


def test_does_not_invent_missing_values():
    s = parse_with_rules(EXAMPLE)
    assert s.accuracy_target is None
    assert s.latency_ms is None
    assert {"accuracy_target", "max_false_reject_rate", "latency_ms", "hardware"} <= set(s.missing)
    assert len(s.clarification_questions) == len(s.missing)


def test_numeric_targets_parsed():
    s = parse_with_rules(
        "We inspect brake discs, need 98% recall, false rejection below 2%, "
        "under 200 ms per image on a Jetson, connected to a PLC."
    )
    assert s.accuracy_target == 0.98
    assert s.max_false_reject_rate == 0.02
    assert s.latency_ms == 200
    assert "jetson" in s.hardware and "plc" in s.integrations


def test_seconds_converted_to_ms():
    assert parse_with_rules("must finish within 2 seconds").latency_ms == 2000


def test_empty_request_lists_everything_missing():
    s = parse_with_rules("hello")
    assert s.task == TaskType.UNKNOWN
    assert "product" in s.missing and "task" in s.missing


def test_default_uses_rules_without_api_key():
    assert parse_requirements(EXAMPLE).parser == "rules"
