import io
import zipfile

from fastapi.testclient import TestClient

from visionflow.api.main import app
from visionflow.synthetic import make_synthetic_dataset

TEXT = "I manufacture metal bearings. Detect scratches and rust. I have 200 images."


def _zip_dir(root) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in root.rglob("*.png"):
            zf.write(p, p.relative_to(root))
    return buf.getvalue()


def test_full_flow_with_approval_gate(tmp_path):
    client = TestClient(app)
    pid = client.post("/projects", json={"name": "Bearings"}).json()["id"]

    # gate: cannot analyse before spec approval
    assert client.post(f"/projects/{pid}/analyze").status_code == 409

    spec = client.post(f"/projects/{pid}/spec", json={"text": TEXT}).json()
    assert spec["product"] == "metal bearings"
    assert "latency_ms" in spec["missing"]
    assert client.post(f"/projects/{pid}/analyze").status_code == 409  # not approved

    assert client.post(f"/projects/{pid}/spec/approve").json()["spec_approved"] is True
    assert client.post(f"/projects/{pid}/analyze").status_code == 409  # no dataset

    root = make_synthetic_dataset(tmp_path / "ds", per_class=40, inject_duplicates=2)
    up = client.post(
        f"/projects/{pid}/dataset",
        files={"file": ("ds.zip", _zip_dir(root), "application/zip")},
    )
    assert up.status_code == 200 and up.json()["images_extracted"] > 100

    report = client.post(f"/projects/{pid}/analyze").json()
    assert report["n_classes"] == 3
    assert len(report["exact_duplicate_groups"]) == 2
    assert client.get(f"/projects/{pid}/report").status_code == 200
    assert "Dataset readiness report" in client.get(f"/projects/{pid}/report.md").text
    assert client.get(f"/projects/{pid}").json()["status"] == "analyzed"


def test_rejects_zip_slip_and_bad_uploads():
    client = TestClient(app)
    pid = client.post("/projects", json={"name": "x"}).json()["id"]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../evil.png", b"x")
    r = client.post(f"/projects/{pid}/dataset", files={"file": ("a.zip", buf.getvalue())})
    assert r.status_code == 400

    r = client.post(f"/projects/{pid}/dataset", files={"file": ("a.zip", b"not a zip")})
    assert r.status_code == 400

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("notes.txt", b"hello")
    r = client.post(f"/projects/{pid}/dataset", files={"file": ("a.zip", buf.getvalue())})
    assert r.status_code == 400


def test_unknown_project_and_bad_id():
    client = TestClient(app)
    assert client.get("/projects/" + "0" * 32).status_code == 404
    assert client.post("/projects", json={"name": "  "}).status_code == 422
