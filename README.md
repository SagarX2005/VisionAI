# VisionFlow AI - Phase 1 (A + B combined)

Turns a client's plain-English inspection request into: a structured spec, a dataset readiness report,
a trained and tested model, an evidence-based acceptance report, and a standalone inspection app.

## What is in the box

| Feature (of the 20) | Where | Status |
|---|---|---|
| Requirement spec parser | `spec/` | Done (rules; optional LLM) |
| Duplicate and leak check | `datalab/duplicates.py` | Done |
| Mislabel detector | `datalab/mislabel.py` (cleanlab) | Done |
| Class balance / sample-size report | `datalab/balance.py` | Done (basic) |
| Auto model bake-off | `models/bakeoff.py` | Done (3 classical candidates + optional ResNet-18) |
| Traceable acceptance tests | `acceptance/criteria.py` | Done |
| Pass / fail / unverified report | `acceptance/engine.py` | Done |
| Generated repo | `generator/builder.py` | Done (standalone FastAPI app + tests + Docker) |
| 3 human gates | API | Spec approval, data-warning acknowledgement, engineer review |
| Auth, background jobs, audit log | `api/` | Shared API key, background job, audit table |

Not built yet: dashboard UI, per-user accounts, calibrated confidence, failure analyzer, retry loop,
fine-tuned CNNs, feasibility score, lighting/camera advisor (Phases 2-4).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                          # 50 tests
visionflow demo-full --out demo_output     # whole pipeline on synthetic data; open demo_output/acceptance_report.md
visionflow run path/to/dataset --spec-text "I manufacture ... need 95% accuracy ..." --out run_output
uvicorn visionflow.api.main:app --reload   # API docs: http://localhost:8000/docs
```
Dataset layout: `root/<class>/*.png` or `root/{train,val,test}/<class>/*.png`.
Name a class `ok`/`good` to enable OK/NG, false-rejection and false-acceptance metrics.

## API flow
`POST /projects` -> `/spec` -> `/spec/approve` (gate 1) -> `/dataset` (zip) -> `/run` (background job; returns `job_id`)
-> poll `GET /jobs/{id}` -> `/acceptance(.md)`, `/report(.md)`, `/manifest`
-> `/review/approve` (gate 3, needs reviewer name) -> `GET /repo.zip`.
If the Data Lab finds blockers the run stops; warnings need `{"accept_data_warnings": true}` (gate 2).
Every step is written to `GET /projects/{id}/audit`. Set `VISIONFLOW_API_KEY` to require `X-API-Key`.

## Honesty rules built into the code
- Missing requirements stay empty and become questions; no acceptance test is invented for an unstated target.
- A requirement is PASSED/FAILED only with measured evidence; otherwise UNVERIFIED (no data for that defect,
  test set < 30 images, no OK class, integrations, dashboard...). "Accepted" needs zero failed AND zero unverified.
- The test split is touched only for the final winner; duplicate groups never straddle splits.
- A run is delivered only if the generated app's own tests actually ran and passed.
- Latency is measured on the build machine and labelled as such.
- Mislabel flags are suspects for human review. Confidence scores are not calibrated.

## What was and was not verified
- Verified here: 50 tests pass; lint clean; end-to-end run on synthetic data produces an app whose own 9 tests pass.
- NOT verified: real NEU / MVTec data, the live LLM parser, the ResNet-18 option (no torch in the build
  environment), Docker/Postgres (`docker-compose.yml` untested), concurrent load.
- Synthetic data is easy: perfect scores there say the plumbing works, not that models will do well on real defects.
  Expect to need CNN features/fine-tuning for real surfaces (Phase 2).

## Known limits
- One shared API key, not per-user accounts; do not expose publicly yet.
- Background jobs run in-process (FastAPI BackgroundTasks); a server restart loses a running job.
- No DB migrations yet (SQLModel creates tables on first start; delete the dev DB when schemas change).
- Uploaded datasets are processed by the same server process; run behind a container with resource limits.
- Generated model files are pickled scikit-learn objects: only load models you built yourself.
