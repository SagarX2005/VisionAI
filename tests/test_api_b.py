import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from helpers import NAMES

from visionflow.api.main import app
from visionflow.db import Job, get_engine
from visionflow.synthetic import make_synthetic_dataset

TEXT = "I manufacture metal bearings. Detect scratches and rust. Need 90% accuracy, false rejection below 5%."


def _zip_dir(root) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in root.rglob("*.png"):
            zf.write(p, p.relative_to(root))
    return buf.getvalue()


def _prepare(client, tmp_path, **ds):
    pid = client.post("/projects", json={"name": "Bearings"}).json()["id"]
    client.post(f"/projects/{pid}/spec", json={"text": TEXT})
    client.post(f"/projects/{pid}/spec/approve")
    root = make_synthetic_dataset(tmp_path / "ds", class_names=NAMES, **ds)
    r = client.post(f"/projects/{pid}/dataset", files={"file": ("ds.zip", _zip_dir(root))})
    assert r.status_code == 200
    return pid


def test_full_pipeline_with_gates_and_audit(tmp_path):
    client = TestClient(app)
    pid = _prepare(client, tmp_path, per_class=120)

    r = client.post(f"/projects/{pid}/run", json={"accept_data_warnings": True})
    assert r.status_code == 202
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "succeeded" and job["step"] == "app_self_test"

    assert client.get(f"/projects/{pid}").json()["status"] == "delivered_for_review"
    manifest = client.get(f"/projects/{pid}/manifest").json()
    assert manifest["app_tests"]["passed"] is True
    acc = client.get(f"/projects/{pid}/acceptance").json()
    assert acc["overall"] in {"accepted", "incomplete"} and acc["criteria"]
    assert "Acceptance report" in client.get(f"/projects/{pid}/acceptance.md").text
    assert client.get(f"/projects/{pid}/report").json()["n_classes"] == 3

    # gate 3: no download before an engineer signs off
    assert client.get(f"/projects/{pid}/repo.zip").status_code == 409
    assert client.post(f"/projects/{pid}/review/approve", json={"reviewer": " "}).status_code == 422
    ok = client.post(f"/projects/{pid}/review/approve", json={"reviewer": "A. Engineer", "note": "checked"})
    assert ok.json()["status"] == "approved_for_delivery"
    dl = client.get(f"/projects/{pid}/repo.zip")
    assert dl.status_code == 200 and zipfile.ZipFile(io.BytesIO(dl.content)).namelist()

    actions = [e["action"] for e in client.get(f"/projects/{pid}/audit").json()]
    for a in (
        "project_created",
        "spec_approved",
        "dataset_uploaded",
        "run_started",
        "run_succeeded",
        "review_approved",
        "package_downloaded",
    ):
        assert a in actions


def test_run_blocked_by_data_warnings_until_acknowledged(tmp_path):
    client = TestClient(app)
    pid = _prepare(client, tmp_path, per_class=60)  # < 100 per class -> warning
    job_id = client.post(f"/projects/{pid}/run").json()["job_id"]
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "blocked" and "100-image" in job["error"]
    assert client.get(f"/projects/{pid}").json()["status"] == "blocked"
    assert client.post(f"/projects/{pid}/review/approve", json={"reviewer": "x"}).status_code == 409

    again = client.post(f"/projects/{pid}/run", json={"accept_data_warnings": True}).json()["job_id"]
    assert client.get(f"/jobs/{again}").json()["status"] == "succeeded"


def test_run_preconditions_and_concurrency_guard(tmp_path):
    client = TestClient(app)
    pid = client.post("/projects", json={"name": "x"}).json()["id"]
    assert client.post(f"/projects/{pid}/run").status_code == 409  # spec not approved
    client.post(f"/projects/{pid}/spec", json={"text": TEXT})
    client.post(f"/projects/{pid}/spec/approve")
    assert client.post(f"/projects/{pid}/run").status_code == 409  # no dataset

    pid2 = _prepare(client, tmp_path, per_class=60)
    from sqlmodel import Session

    with Session(get_engine()) as s:
        s.add(Job(project_id=pid2, status="running"))
        s.commit()
    assert client.post(f"/projects/{pid2}/run").status_code == 409  # already running


def test_new_dataset_invalidates_review(tmp_path):
    client = TestClient(app)
    pid = _prepare(client, tmp_path, per_class=120)
    client.post(f"/projects/{pid}/run", json={"accept_data_warnings": True})
    client.post(f"/projects/{pid}/review/approve", json={"reviewer": "E"})
    assert client.get(f"/projects/{pid}/repo.zip").status_code == 200
    root = tmp_path / "ds"
    client.post(f"/projects/{pid}/dataset", files={"file": ("ds.zip", _zip_dir(root))})
    assert client.get(f"/projects/{pid}/repo.zip").status_code == 409


def test_api_key_auth(monkeypatch):
    monkeypatch.setenv("VISIONFLOW_API_KEY", "s3cret")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/projects").status_code == 401
    assert client.get("/projects", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/projects", headers={"X-API-Key": "s3cret"}).status_code == 200
    r = client.post("/projects", json={"name": "p"}, headers={"X-API-Key": "s3cret"})
    assert r.status_code == 201


@pytest.mark.parametrize("path", ["/projects/{}/manifest", "/projects/{}/acceptance", "/projects/{}/repo.zip"])
def test_artifacts_404_or_409_before_run(path):
    client = TestClient(app)
    pid = client.post("/projects", json={"name": "x"}).json()["id"]
    assert client.get(path.format(pid)).status_code in (404, 409)
