# Phase 1 architecture (A + B)

```
request text -> spec parser (rules | LLM) -> finalize() -> RequirementSpec
                                      GATE 1: client approves spec
dataset.zip -> safe extract -> Data Lab -> DatasetReport + readiness verdict
                               GATE 2: blockers stop the run; warnings need acknowledgement
   -> bake-off (group-aware split; candidates chosen on val; winner scored once on test)
   -> acceptance (criteria derived from the spec; PASSED / FAILED / UNVERIFIED with evidence)
   -> generate standalone inspection app (model + API + tests + reports + Dockerfile)
   -> run the app's own tests (must pass)
                               GATE 3: engineer review -> download
```

Modules: `spec/` `datalab/` `models/` `acceptance/` `generator/` `pipeline.py` `api/` `db.py` `cli.py`.
Contracts live in `schemas.py`. Every decision that affects a client claim is plain, tested code; the LLM
(optional) only helps turn text into the spec, and `finalize()` computes gaps deterministically.

## Extension points
- `models/features.py`: add extractors (self-contained; it is copied into generated apps).
- `models/bakeoff.py::default_candidates`: add candidates (fine-tuned CNN, anomaly detection).
- `acceptance/criteria.py`: add new requirement types.
