"""Phase 1 pipeline: Data Lab -> gates -> bake-off -> acceptance -> generated app -> app self-test.

Nothing is reported as delivered unless the generated app's own tests actually ran and passed.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from visionflow.acceptance import evaluate_acceptance, render_acceptance_markdown
from visionflow.acceptance.engine import save_acceptance
from visionflow.datalab import analyze_dataset, render_markdown
from visionflow.datalab.loader import load_dataset
from visionflow.generator import build_inspection_app, zip_app
from visionflow.models import run_bakeoff
from visionflow.models.bakeoff import SPLITS, make_splits
from visionflow.models.features import TextureFeatures
from visionflow.schemas import RequirementSpec, RunManifest, StepRecord


class PipelineBlocked(Exception):
    """A human gate or a data blocker stopped the run (not a crash)."""

    def __init__(self, reasons: list[str], needs_acknowledgement: bool = False) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons
        self.needs_acknowledgement = needs_acknowledgement


def _run_app_tests(app_dir: Path) -> dict:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=app_dir,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return {"ran": True, "passed": False, "output": "timed out after 180 s"}
    tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-8:])
    return {"ran": True, "passed": proc.returncode == 0, "output": tail}


def run_pipeline(
    dataset_dir: str | Path,
    spec: RequirementSpec,
    out_dir: str | Path,
    accept_warnings: bool = False,
    seed: int = 0,
    use_cnn: bool = False,
    on_step: Callable[[str], None] | None = None,
) -> RunManifest:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(status="failed", created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def step(name: str, fn):
        if on_step:
            on_step(name)
        t0 = time.perf_counter()
        try:
            result = fn()
        except PipelineBlocked:
            manifest.steps.append(StepRecord(name=name, status="failed", seconds=round(time.perf_counter() - t0, 2)))
            raise
        except Exception as exc:
            manifest.steps.append(
                StepRecord(
                    name=name, status="failed", seconds=round(time.perf_counter() - t0, 2), detail=str(exc)[:300]
                )
            )
            raise
        manifest.steps.append(StepRecord(name=name, status="ok", seconds=round(time.perf_counter() - t0, 2)))
        return result

    try:
        # 1. Data Lab
        report = step("data_lab", lambda: analyze_dataset(dataset_dir, extractor=TextureFeatures()))
        (out / "dataset_report.json").write_text(report.model_dump_json(indent=2))
        dataset_md = render_markdown(report)
        (out / "dataset_report.md").write_text(dataset_md)
        manifest.dataset_verdict = report.readiness.verdict

        # 2. Gate 2: data readiness
        if report.readiness.verdict == "not_ready":
            raise PipelineBlocked(report.readiness.blockers)
        if report.readiness.verdict == "ready_with_warnings" and not accept_warnings:
            raise PipelineBlocked(report.readiness.warnings, needs_acknowledgement=True)

        # 3. Bake-off on usable (non-corrupt) images
        corrupt = {i.path for i in report.integrity_issues if i.issue == "corrupt"}
        records = [r for r in load_dataset(dataset_dir) if r.path not in corrupt]
        dup_groups = [g.members for g in report.exact_duplicate_groups + report.near_duplicate_groups]
        model_dir = out / "model"
        bakeoff = step(
            "bakeoff",
            lambda: run_bakeoff(records, dup_groups, dataset_dir, model_dir, seed=seed, use_cnn=use_cnn),
        )
        if bakeoff.winner is None:
            raise RuntimeError("; ".join(bakeoff.notes) or "No model could be trained.")
        manifest.winner = bakeoff.winner

        # 4. Acceptance
        acceptance = step("acceptance", lambda: evaluate_acceptance(spec, bakeoff, {"report": True}))
        save_acceptance(acceptance, bakeoff, out)
        manifest.acceptance_overall = acceptance.overall
        acceptance_md = render_acceptance_markdown(acceptance, bakeoff)

        # 5. Generate the app (samples come from the held-out test split)
        splits, _ = make_splits(records, dup_groups, seed)
        samples, seen = [], {}
        for i in splits[SPLITS[2]]:
            r = records[i]
            if seen.get(r.label, 0) < 2:
                samples.append((r.label, Path(r.path)))
                seen[r.label] = seen.get(r.label, 0) + 1
        app_dir = step(
            "generate_app",
            lambda: build_inspection_app(
                out / "inspection_app",
                model_dir / "model.joblib",
                spec,
                bakeoff,
                acceptance,
                dataset_md,
                acceptance_md,
                samples,
            ),
        )

        # 6. The generated app must pass its own tests, for real
        tests = step("app_self_test", lambda: _run_app_tests(app_dir))
        manifest.app_tests = tests
        if not tests["passed"]:
            raise RuntimeError(f"Generated app failed its own tests:\n{tests['output']}")

        manifest.app_dir = str(app_dir)
        manifest.app_zip = str(zip_app(app_dir))
        manifest.status = "delivered_for_review"
    except PipelineBlocked as blocked:
        manifest.status = "blocked"
        manifest.blocked_reason = blocked.reasons
    except Exception as exc:  # noqa: BLE001 - recorded in the manifest, not swallowed
        manifest.status = "failed"
        manifest.error = f"{type(exc).__name__}: {exc}"[:500]
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return manifest
