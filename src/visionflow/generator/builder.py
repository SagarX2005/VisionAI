"""Generate a standalone, runnable inspection app from a trained model.

The generated project has NO dependency on VisionFlow: it ships its own copy of the feature
extractor, the model file, a FastAPI service, tests, a Dockerfile and the evidence reports.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from visionflow import __version__
from visionflow.models import features as features_module
from visionflow.schemas import AcceptanceReport, BakeoffResult, RequirementSpec

PREDICT_PY = '''"""Load the trained model and inspect one image."""

from __future__ import annotations

from pathlib import Path

import joblib

from .features import get_extractor

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
# Placeholder threshold. Scores are raw model probabilities and are NOT calibrated, so tune this
# with your own data before relying on it.
REVIEW_BELOW = 0.60


class Inspector:
    def __init__(self, model_path: str | Path | None = None, review_below: float = REVIEW_BELOW) -> None:
        bundle = joblib.load(model_path or MODEL_DIR / "model.joblib")
        self.pipeline = bundle["pipeline"]
        self.classes: list[str] = bundle["classes"]
        self.ok_class: str | None = bundle["ok_class"]
        self.extractor = get_extractor(bundle["extractor"])
        self.review_below = review_below

    def inspect(self, image_path: str | Path) -> dict:
        proba = self.pipeline.predict_proba(self.extractor([str(image_path)]))[0]
        best = int(proba.argmax())
        label, confidence = self.classes[best], float(proba[best])
        if confidence < self.review_below:
            verdict = "REVIEW"  # low confidence -> send to a human
        elif self.ok_class is None:
            verdict = "N/A"  # this model has no OK class, so only the label is meaningful
        else:
            verdict = "OK" if label == self.ok_class else "NG"
        return {
            "label": label,
            "confidence": round(confidence, 4),
            "verdict": verdict,
            "scores": {c: round(float(p), 4) for c, p in zip(self.classes, proba, strict=True)},
        }
'''

API_PY = '''"""Inspection API: POST an image, get a verdict."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from .predict import MODEL_DIR, Inspector

MAX_BYTES = 10 * 1024 * 1024
app = FastAPI(title="Inspection API")
_inspector: Inspector | None = None


def inspector() -> Inspector:
    global _inspector
    if _inspector is None:
        _inspector = Inspector()
    return _inspector


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    return json.loads((MODEL_DIR / "model_card.json").read_text())


@app.post("/inspect")
async def inspect(file: UploadFile = File(...)) -> dict:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB.")
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception as exc:
        raise HTTPException(400, "Upload is not a valid image.") from exc
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.img"
        path.write_bytes(data)
        return inspector().inspect(path)
'''

TEST_PY = """import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.api import app  # noqa: E402
from app.predict import Inspector  # noqa: E402

SAMPLES = sorted((ROOT / "samples").glob("*.*"))


def test_samples_exist():
    assert SAMPLES, "samples/ is empty"


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda p: p.name)
def test_inspector_returns_valid_result(sample):
    insp = Inspector()
    out = insp.inspect(sample)
    assert out["label"] in insp.classes
    assert 0.0 <= out["confidence"] <= 1.0
    assert out["verdict"] in {"OK", "NG", "REVIEW", "N/A"}
    assert abs(sum(out["scores"].values()) - 1.0) < 0.01


def test_api_flow():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    assert "classes" in client.get("/model-info").json()
    sample = SAMPLES[0]
    r = client.post("/inspect", files={"file": (sample.name, sample.read_bytes(), "image/png")})
    assert r.status_code == 200 and "verdict" in r.json()


def test_api_rejects_non_image():
    client = TestClient(app)
    r = client.post("/inspect", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400
"""


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _requirements(extractor: str) -> str:
    pins = []
    for pkg in (
        "numpy",
        "pillow",
        "scikit-learn",
        "joblib",
        "fastapi",
        "uvicorn",
        "python-multipart",
        "httpx",
        "pytest",
    ):
        v = _version(pkg)
        pins.append(f"{pkg}=={v}" if v else pkg)
    if extractor == "resnet18":
        pins += ["torch", "torchvision"]
    return "\n".join(pins) + "\n"


def _client_readme(spec: RequirementSpec, bakeoff: BakeoffResult, acc: AcceptanceReport) -> str:
    m = bakeoff.test_metrics
    lines = [
        f"# Inspection prototype{f' - {spec.product}' if spec.product else ''}",
        "",
        "Generated by VisionFlow AI. **This is a prototype for engineer review, not a certified or "
        "production-approved inspection system.**",
        "",
        "## Status against your requirements",
        f"**{acc.overall.upper()}** - {acc.counts['passed']} passed, {acc.counts['failed']} failed, "
        f"{acc.counts['unverified']} could not be verified. See `reports/acceptance_report.md` for evidence.",
        "",
    ]
    if m:
        lines += [
            f"- Model: `{bakeoff.winner}`, tested on {m.n} images it never saw during training.",
            f"- Accuracy on that test set: {m.accuracy:.1%}",
        ]
        if bakeoff.latency:
            lines.append(
                f"- Speed: p95 {bakeoff.latency.p95_ms} ms per image on {bakeoff.latency.measured_on} "
                "(not your target hardware)."
            )
    if acc.unspecified_targets:
        lines += [
            "",
            "Targets you have not given us (so nothing was tested for them): " + ", ".join(acc.unspecified_targets),
        ]
    lines += [
        "",
        "## Run it",
        "```bash",
        "pip install -r requirements.txt",
        "pytest -q                          # verifies the packaged model loads and answers",
        "uvicorn app.api:app --port 8000     # then POST an image to /inspect",
        "curl -F file=@samples/<image> http://localhost:8000/inspect",
        "```",
        "Or with Docker: `docker build -t inspection . && docker run -p 8000:8000 inspection`",
        "",
        "## Reading a result",
        "- `verdict`: OK / NG, or REVIEW when the model is not confident (send to a person).",
        "- `confidence` is the model's raw probability. It is **not calibrated**: 0.9 does not mean "
        "'right 90% of the time'.",
        "",
        "## Limits",
        "- Trained only on the images you provided; new lighting, cameras or product variants need re-testing.",
        "- Defect classes with no examples in your data cannot be detected.",
        "- Any physical-line deployment needs human sign-off.",
        "",
    ]
    return "\n".join(lines)


def build_inspection_app(
    out_dir: str | Path,
    model_path: str | Path,
    spec: RequirementSpec,
    bakeoff: BakeoffResult,
    acceptance: AcceptanceReport,
    dataset_report_md: str,
    acceptance_md: str,
    samples: list[tuple[str, Path]],
) -> Path:
    root = Path(out_dir)
    if root.exists():
        shutil.rmtree(root)
    for sub in ("app", "model", "reports", "samples", "tests"):
        (root / sub).mkdir(parents=True)

    (root / "app" / "__init__.py").write_text("")
    shutil.copy(features_module.__file__, root / "app" / "features.py")
    (root / "app" / "predict.py").write_text(PREDICT_PY)
    (root / "app" / "api.py").write_text(API_PY)
    (root / "tests" / "test_smoke.py").write_text(TEST_PY)

    shutil.copy(model_path, root / "model" / "model.joblib")
    import joblib

    bundle = joblib.load(model_path)
    m = bakeoff.test_metrics
    card = {
        "model": bakeoff.winner,
        "feature_extractor": bundle["extractor"],
        "classes": bundle["classes"],
        "ok_class": bundle["ok_class"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": f"visionflow {__version__}",
        "seed": bundle["seed"],
        "split": bakeoff.split.model_dump(),
        "test_metrics": (
            {
                "n": m.n,
                "accuracy": round(m.accuracy, 4),
                "macro_f1": round(m.macro_f1, 4),
                "false_reject_rate": m.false_reject_rate,
                "false_accept_rate": m.false_accept_rate,
            }
            if m
            else None
        ),
        "latency": bakeoff.latency.model_dump() if bakeoff.latency else None,
        "dataset_fingerprint": bakeoff.dataset_fingerprint,
        "library_versions": bakeoff.library_versions,
        "acceptance_overall": acceptance.overall,
        "intended_use": "Prototype visual inspection on images like the training data.",
        "limitations": [
            "Probabilities are not calibrated.",
            "Latency was measured on the build machine, not target hardware.",
            "Not validated for safety-critical use.",
        ],
    }
    (root / "model" / "model_card.json").write_text(json.dumps(card, indent=2))

    (root / "reports" / "dataset_report.md").write_text(dataset_report_md)
    (root / "reports" / "acceptance_report.md").write_text(acceptance_md)
    (root / "reports" / "acceptance_report.json").write_text(acceptance.model_dump_json(indent=2))
    (root / "reports" / "bakeoff.json").write_text(bakeoff.model_dump_json(indent=2))
    (root / "reports" / "requirement_spec.json").write_text(spec.model_dump_json(indent=2, exclude={"source_text"}))

    for label, src in samples:
        shutil.copy(src, root / "samples" / f"{label}__{Path(src).name}")

    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    (root / "requirements.txt").write_text(_requirements(bundle["extractor"]))
    (root / "Dockerfile").write_text(
        f"FROM python:{py}-slim\nWORKDIR /app\nCOPY requirements.txt .\n"
        "RUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nEXPOSE 8000\n"
        'CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]\n'
    )
    (root / "README.md").write_text(_client_readme(spec, bakeoff, acceptance))
    return root


def zip_app(app_dir: str | Path) -> Path:
    app_dir = Path(app_dir)
    archive = shutil.make_archive(str(app_dir), "zip", root_dir=app_dir.parent, base_dir=app_dir.name)
    return Path(archive)
