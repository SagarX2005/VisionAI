"""Command line: parse a spec, analyse a dataset, or run a self-contained demo."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from visionflow.datalab import analyze_dataset, render_markdown
from visionflow.pipeline import run_pipeline
from visionflow.spec import parse_requirements
from visionflow.synthetic import make_synthetic_dataset

DEMO_SPEC = (
    "I manufacture metal bearings. Detect scratches, rust and cracks. I have 450 images. "
    "Need 90% accuracy, false rejection below 5%, under 500 ms. Generate inspection reports and a dashboard."
)


def _print_manifest(m) -> None:
    print(f"Status: {m.status}")
    print(f"Data verdict: {m.dataset_verdict} | winner: {m.winner} | acceptance: {m.acceptance_overall}")
    for st in m.steps:
        print(f"  [{st.status}] {st.name} ({st.seconds}s) {st.detail}")
    if m.blocked_reason:
        print("Blocked by:", *m.blocked_reason, sep="\n  - ")
    if m.error:
        print("Error:", m.error)
    if m.app_dir:
        print(f"Generated app: {m.app_dir}\nZip: {m.app_zip}\nApp self-test: {m.app_tests.get('passed')}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="visionflow")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("spec", help="Turn a plain-English request into a structured spec")
    sp.add_argument("text")
    sp.add_argument("--llm", action="store_true", help="force the LLM parser")

    an = sub.add_parser("analyze", help="Dataset readiness report for root/<class>/<image>")
    an.add_argument("folder")
    an.add_argument("--out", help="write dataset_report.json and .md here")
    an.add_argument("--min-per-class", type=int, default=100)

    sub.add_parser("demo", help="Data Lab on a synthetic dataset with injected problems")

    rn = sub.add_parser("run", help="Full pipeline: Data Lab -> train -> acceptance -> generated app")
    rn.add_argument("folder")
    rn.add_argument("--spec-text", required=True, help="the client's plain-English request")
    rn.add_argument("--out", default="run_output")
    rn.add_argument("--accept-warnings", action="store_true", help="acknowledge data warnings (gate 2)")
    rn.add_argument("--cnn", action="store_true", help="also try ResNet-18 features (needs torch)")

    df = sub.add_parser("demo-full", help="Full pipeline on a synthetic ok/scratch/rust dataset")
    df.add_argument("--out", default="demo_output")
    args = ap.parse_args(argv)

    if args.cmd == "spec":
        spec = parse_requirements(args.text, use_llm=True if args.llm else None)
        print(spec.model_dump_json(indent=2, exclude={"source_text"}))
        return 0

    if args.cmd == "analyze":
        report = analyze_dataset(args.folder, min_per_class=args.min_per_class)
        md = render_markdown(report)
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "dataset_report.json").write_text(report.model_dump_json(indent=2))
            (out / "dataset_report.md").write_text(md)
        print(md)
        return 0

    if args.cmd == "run":
        spec = parse_requirements(args.spec_text)
        m = run_pipeline(args.folder, spec, args.out, accept_warnings=args.accept_warnings, use_cnn=args.cnn)
        _print_manifest(m)
        return 0 if m.status == "delivered_for_review" else 1

    if args.cmd == "demo-full":
        with tempfile.TemporaryDirectory() as tmp:
            make_synthetic_dataset(tmp, per_class=150, class_names=("ok", "scratch", "rust"))
            m = run_pipeline(tmp, parse_requirements(DEMO_SPEC, use_llm=False), args.out, accept_warnings=True)
        _print_manifest(m)
        print(f"Read {args.out}/acceptance_report.md - note 'crack' is UNVERIFIED because the demo data has none.")
        return 0 if m.status == "delivered_for_review" else 1

    with tempfile.TemporaryDirectory() as tmp:
        make_synthetic_dataset(tmp, per_class=60, inject_duplicates=3, swap_labels=4)
        print(render_markdown(analyze_dataset(tmp)))
        print(json.dumps({"note": "synthetic demo data, deleted after this run"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
