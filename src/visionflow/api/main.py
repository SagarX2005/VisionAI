"""FastAPI app.

Flow:  project -> spec -> [gate 1: approve spec] -> dataset zip -> run (background job)
       -> data gate (blockers/warnings) -> bake-off -> acceptance -> generated app
       -> [gate 3: engineer review] -> download.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from sqlmodel import Session, select

from visionflow import __version__
from visionflow.api import storage
from visionflow.api.auth import require_api_key
from visionflow.config import max_upload_bytes
from visionflow.datalab import analyze_dataset, render_markdown
from visionflow.db import AuditEvent, Job, Project, get_engine, get_session
from visionflow.pipeline import run_pipeline
from visionflow.schemas import AcceptanceReport, DatasetReport, RequirementSpec, RunManifest
from visionflow.spec import parse_requirements

app = FastAPI(title="VisionFlow AI", version=__version__)
router = APIRouter(dependencies=[Depends(require_api_key)])


class ProjectCreate(BaseModel):
    name: str


class SpecRequest(BaseModel):
    text: str
    use_llm: bool | None = None


class RunRequest(BaseModel):
    accept_data_warnings: bool = False
    seed: int = 0
    use_cnn: bool = False


class ReviewRequest(BaseModel):
    reviewer: str
    note: str = ""


def _get(session: Session, project_id: str) -> Project:
    project = session.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found.")
    return project


def _audit(session: Session, project_id: str, actor: str, action: str, detail: str = "") -> None:
    session.add(AuditEvent(project_id=project_id, actor=actor, action=action, detail=detail[:500]))


def _run_dir(project_id: str) -> Path:
    return storage.project_dir(project_id) / "run"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


# ----------------------------------------------------------------------------- projects


@router.post("/projects", status_code=201)
def create_project(
    body: ProjectCreate, session: Session = Depends(get_session), actor: str = Depends(require_api_key)
) -> Project:
    if not body.name.strip():
        raise HTTPException(422, "Project name is required.")
    project = Project(name=body.name.strip())
    session.add(project)
    _audit(session, project.id, actor, "project_created", project.name)
    session.commit()
    session.refresh(project)
    return project


@router.get("/projects")
def list_projects(session: Session = Depends(get_session)) -> list[Project]:
    return list(session.exec(select(Project)))


@router.get("/projects/{project_id}")
def get_project(project_id: str, session: Session = Depends(get_session)) -> Project:
    return _get(session, project_id)


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(
    project_id: str, session: Session = Depends(get_session), actor: str = Depends(require_api_key)
) -> None:
    project = _get(session, project_id)
    shutil.rmtree(storage.project_dir(project_id), ignore_errors=True)
    for job in session.exec(select(Job).where(Job.project_id == project_id)):
        session.delete(job)
    for ev in session.exec(select(AuditEvent).where(AuditEvent.project_id == project_id)):
        session.delete(ev)
    session.delete(project)
    session.commit()


@router.get("/projects/{project_id}/audit")
def audit_log(project_id: str, session: Session = Depends(get_session)) -> list[AuditEvent]:
    _get(session, project_id)
    return list(session.exec(select(AuditEvent).where(AuditEvent.project_id == project_id).order_by(AuditEvent.id)))


# ----------------------------------------------------------------------------- spec (gate 1)


@router.post("/projects/{project_id}/spec")
def create_spec(
    project_id: str,
    body: SpecRequest,
    session: Session = Depends(get_session),
    actor: str = Depends(require_api_key),
) -> RequirementSpec:
    project = _get(session, project_id)
    if not body.text.strip():
        raise HTTPException(422, "Describe the project in the text field.")
    try:
        spec = parse_requirements(body.text, use_llm=body.use_llm)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"Requirement parsing failed: {exc}") from exc
    project.spec_json = spec.model_dump_json()
    project.spec_approved = False
    project.review_approved = False
    project.status = "spec_ready"
    session.add(project)
    _audit(session, project_id, actor, "spec_created", f"parser={spec.parser}; missing={spec.missing}")
    session.commit()
    return spec


@router.get("/projects/{project_id}/spec")
def read_spec(project_id: str, session: Session = Depends(get_session)) -> RequirementSpec:
    project = _get(session, project_id)
    if not project.spec_json:
        raise HTTPException(404, "No spec yet. POST text to /spec first.")
    return RequirementSpec.model_validate_json(project.spec_json)


@router.post("/projects/{project_id}/spec/approve")
def approve_spec(
    project_id: str, session: Session = Depends(get_session), actor: str = Depends(require_api_key)
) -> Project:
    """Human gate 1: the client confirms the spec (and its stated gaps/assumptions)."""
    project = _get(session, project_id)
    if not project.spec_json:
        raise HTTPException(409, "Create a spec before approving it.")
    project.spec_approved = True
    project.status = "spec_approved"
    session.add(project)
    _audit(session, project_id, actor, "spec_approved")
    session.commit()
    session.refresh(project)
    return project


# ----------------------------------------------------------------------------- dataset


@router.post("/projects/{project_id}/dataset")
async def upload_dataset(
    project_id: str,
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    actor: str = Depends(require_api_key),
) -> dict:
    project = _get(session, project_id)
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        size = 0
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > max_upload_bytes():
                Path(tmp.name).unlink(missing_ok=True)
                raise HTTPException(413, "Upload exceeds the size limit.")
            tmp.write(chunk)
    try:
        n = storage.extract_dataset_zip(project_id, Path(tmp.name))
    except storage.UploadError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    project.dataset_uploaded = True
    project.review_approved = False
    project.status = "dataset_uploaded"
    session.add(project)
    _audit(session, project_id, actor, "dataset_uploaded", f"{n} images")
    session.commit()
    return {"images_extracted": n}


@router.post("/projects/{project_id}/analyze")
def analyze(project_id: str, session: Session = Depends(get_session)) -> DatasetReport:
    """Data Lab only (synchronous; fine for small sets - use /run for the full pipeline)."""
    project = _get(session, project_id)
    if not project.spec_approved:
        raise HTTPException(409, "Approve the requirement spec before analysing data.")
    if not project.dataset_uploaded:
        raise HTTPException(409, "Upload a dataset first.")
    try:
        report = analyze_dataset(storage.dataset_dir(project_id))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc
    out = storage.project_dir(project_id)
    (out / "dataset_report.json").write_text(report.model_dump_json(indent=2))
    (out / "dataset_report.md").write_text(render_markdown(report))
    project.status = "analyzed"
    session.add(project)
    session.commit()
    return report


@router.get("/projects/{project_id}/report")
def get_report(project_id: str, session: Session = Depends(get_session)) -> DatasetReport:
    _get(session, project_id)
    for path in (_run_dir(project_id) / "dataset_report.json", storage.project_dir(project_id) / "dataset_report.json"):
        if path.exists():
            return DatasetReport.model_validate_json(path.read_text())
    raise HTTPException(404, "No report yet. Run /analyze or /run first.")


@router.get("/projects/{project_id}/report.md", response_class=PlainTextResponse)
def get_report_md(project_id: str, session: Session = Depends(get_session)) -> str:
    _get(session, project_id)
    for path in (_run_dir(project_id) / "dataset_report.md", storage.project_dir(project_id) / "dataset_report.md"):
        if path.exists():
            return path.read_text()
    raise HTTPException(404, "No report yet. Run /analyze or /run first.")


# ----------------------------------------------------------------------------- pipeline job


def _run_job(project_id: str, job_id: str, body: RunRequest) -> None:
    """Runs in a background thread. Never raises: failures are recorded on the job."""
    from sqlmodel import Session as S

    with S(get_engine()) as session:
        job, project = session.get(Job, job_id), session.get(Project, project_id)
        job.status, project.status = "running", "running"
        session.add_all([job, project])
        session.commit()

        def on_step(name: str) -> None:
            job.step = name
            session.add(job)
            session.commit()

        try:
            spec = RequirementSpec.model_validate_json(project.spec_json)
            manifest = run_pipeline(
                storage.dataset_dir(project_id),
                spec,
                _run_dir(project_id),
                accept_warnings=body.accept_data_warnings,
                seed=body.seed,
                use_cnn=body.use_cnn,
                on_step=on_step,
            )
            job.status = {"delivered_for_review": "succeeded", "blocked": "blocked"}.get(manifest.status, "failed")
            project.status = manifest.status
            job.error = manifest.error or ("; ".join(manifest.blocked_reason) or None)
        except Exception as exc:  # noqa: BLE001
            job.status, project.status, job.error = "failed", "failed", f"{type(exc).__name__}: {exc}"[:500]
        job.finished_at = datetime.now(timezone.utc)
        session.add_all([job, project])
        _audit(session, project_id, "system", f"run_{job.status}", job.error or "")
        session.commit()


@router.post("/projects/{project_id}/run", status_code=202)
def start_run(
    project_id: str,
    background: BackgroundTasks,
    body: RunRequest | None = None,
    session: Session = Depends(get_session),
    actor: str = Depends(require_api_key),
) -> dict:
    body = body or RunRequest()
    project = _get(session, project_id)
    if not project.spec_approved:
        raise HTTPException(409, "Approve the requirement spec first.")
    if not project.dataset_uploaded:
        raise HTTPException(409, "Upload a dataset first.")
    active = session.exec(
        select(Job).where(Job.project_id == project_id, Job.status.in_(["queued", "running"]))
    ).first()
    if active:
        raise HTTPException(409, f"A run is already in progress (job {active.id}).")
    job = Job(project_id=project_id)
    project.review_approved = False
    session.add_all([job, project])
    _audit(session, project_id, actor, "run_started", body.model_dump_json())
    session.commit()
    background.add_task(_run_job, project_id, job.id, body)
    return {"job_id": job.id}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, session: Session = Depends(get_session)) -> Job:
    job = session.get(Job, job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return job


@router.get("/projects/{project_id}/manifest")
def get_manifest(project_id: str, session: Session = Depends(get_session)) -> RunManifest:
    _get(session, project_id)
    path = _run_dir(project_id) / "manifest.json"
    if not path.exists():
        raise HTTPException(404, "No run yet.")
    return RunManifest.model_validate_json(path.read_text())


@router.get("/projects/{project_id}/acceptance")
def get_acceptance(project_id: str, session: Session = Depends(get_session)) -> AcceptanceReport:
    _get(session, project_id)
    path = _run_dir(project_id) / "acceptance_report.json"
    if not path.exists():
        raise HTTPException(404, "No acceptance report yet.")
    return AcceptanceReport.model_validate_json(path.read_text())


@router.get("/projects/{project_id}/acceptance.md", response_class=PlainTextResponse)
def get_acceptance_md(project_id: str, session: Session = Depends(get_session)) -> str:
    _get(session, project_id)
    path = _run_dir(project_id) / "acceptance_report.md"
    if not path.exists():
        raise HTTPException(404, "No acceptance report yet.")
    return path.read_text()


# ----------------------------------------------------------------------------- gate 3 + delivery


@router.post("/projects/{project_id}/review/approve")
def approve_review(
    project_id: str,
    body: ReviewRequest,
    session: Session = Depends(get_session),
    actor: str = Depends(require_api_key),
) -> Project:
    """Human gate 3: an engineer has reviewed the evidence and releases the package."""
    project = _get(session, project_id)
    if project.status != "delivered_for_review":
        raise HTTPException(409, "Nothing to review: the last run did not finish successfully.")
    if not body.reviewer.strip():
        raise HTTPException(422, "Reviewer name is required.")
    project.review_approved = True
    project.status = "approved_for_delivery"
    session.add(project)
    _audit(session, project_id, actor, "review_approved", f"{body.reviewer}: {body.note}")
    session.commit()
    session.refresh(project)
    return project


@router.get("/projects/{project_id}/repo.zip")
def download_app(
    project_id: str, session: Session = Depends(get_session), actor: str = Depends(require_api_key)
) -> FileResponse:
    project = _get(session, project_id)
    if not project.review_approved:
        raise HTTPException(409, "An engineer must approve the run before the package can be downloaded.")
    manifest = json.loads((_run_dir(project_id) / "manifest.json").read_text())
    zip_path = Path(manifest["app_zip"])
    if not zip_path.exists():
        raise HTTPException(404, "Package file is missing.")
    _audit(session, project_id, actor, "package_downloaded")
    session.commit()
    return FileResponse(zip_path, filename="inspection_app.zip", media_type="application/zip")


app.include_router(router)
