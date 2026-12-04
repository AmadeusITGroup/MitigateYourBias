"""Command line interface.

mitigate-your-bias demo [hiring_screening|travel_assistant]
mitigate-your-bias run --input data.csv --label y_true --sensitive sex,age_group
mitigate-your-bias app
mitigate-your-bias explain [--evidence evidence.json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .evidence import to_markdown
from .llm_client import credentials_available, explain_evidence, load_env, model_name
from .scenarios import SCENARIOS, RunResult, analyze_frame, run_scenario

# Theme passed to Streamlit as flags. Streamlit reads a config file from the working directory,
# not from the package, so flags are the way to keep the look the same after pip install.
STREAMLIT_THEME = [
    "--theme.base",
    "light",
    "--theme.primaryColor",
    "#2563EB",
    "--theme.backgroundColor",
    "#F5F8FC",
    "--theme.secondaryBackgroundColor",
    "#FFFFFF",
    "--theme.textColor",
    "#152238",
    "--client.toolbarMode",
    "minimal",
]

NO_CREDENTIALS_MSG = (
    "No Azure OpenAI credentials found, so the plain-language explanation is skipped.\n"
    "Copy .env.example to .env and fill in AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT."
)


def _print_result(run: RunResult) -> None:
    print(f"Fairness criterion : {run.criterion['criterion']}")
    print(f"  why: {run.criterion['rationale']}")
    m = run.mitigation
    print(f"Mitigation         : {m['method']} ({m['stage']}), {m['citation']}")
    at = run.accuracy_tradeoff
    print(
        f"Accuracy           : {at['accuracy_before']} -> {at['accuracy_after']} "
        f"(change {at['delta']:+})"
    )
    print("\nBefore -> after (* = primary criterion):")
    primary = run.criterion["primary_metric"]
    for name, ba in run.before_after.items():
        mark = "*" if name == primary else " "
        print(f"  {mark} {name:32s} {ba['before']:>7} -> {ba['after']:<7} (change {ba['delta']:+})")
    a = run.evidence["assessment"]
    print(
        f"\nPrimary criterion passed: {a['primary_criterion_passed']}   "
        f"worst-served group: {a['worst_group']}"
    )


def _write_report(run: RunResult, out_dir: str, stem: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}_evidence.json").write_text(
        json.dumps(run.evidence, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / f"{stem}_report.md").write_text(to_markdown(run.evidence), encoding="utf-8")
    print(f"\nWrote:\n  {out / f'{stem}_evidence.json'}\n  {out / f'{stem}_report.md'}")


def _maybe_explain(run: RunResult, wanted: bool) -> None:
    if wanted:
        _print_explanation(run.evidence)


def _print_explanation(evidence: dict) -> int:
    load_env()
    if not credentials_available():
        print("\n" + NO_CREDENTIALS_MSG)
        return 0
    print(f"\nPlain-language summary ({model_name()}):")
    text = explain_evidence(evidence)
    print(text if text else "The explanation service did not answer; the report above is complete.")
    return 0


def cmd_demo(a) -> int:
    scenario = SCENARIOS[a.scenario]()
    run = run_scenario(scenario)
    print(f"Scenario : {scenario.title}")
    print(f"Question : {scenario.decision_question}")
    print(f"AI Act   : {scenario.ai_act_scope}")
    print(f"Protected: {', '.join(scenario.attribute_names)} (checked in combination)")
    print("Data     : synthetic, generated with a fixed seed, no personal data")
    print(f"Injected bias: {scenario.bias_story}\n")
    _print_result(run)
    _write_report(run, a.out, a.scenario)
    _maybe_explain(run, a.explain)
    return 0


def cmd_run(a) -> int:
    import pandas as pd

    try:
        df = pd.read_csv(a.input)
        sensitive = [s.strip() for s in a.sensitive.split(",") if s.strip()]
        run = analyze_frame(
            df,
            a.label,
            sensitive,
            a.pred,
            intervention=a.intervention,
            base_rates_differ=not a.equal_base_rates,
            dataset_id=Path(a.input).name,
        )
    except OSError as exc:
        print(f"Could not read {a.input}: {exc.strerror or exc}.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    _print_result(run)
    _write_report(run, a.out, Path(a.input).stem)
    _maybe_explain(run, a.explain)
    return 0


def cmd_app(a) -> int:
    app_path = Path(__file__).parent / "webapp" / "app.py"
    if not app_path.exists():
        print(f"The Streamlit app was not found at {app_path}.", file=sys.stderr)
        return 1
    print(f"Starting the app at http://localhost:{a.port}  (Ctrl+C to stop)")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(a.port),
        "--server.headless",
        str(a.headless).lower(),
        "--browser.gatherUsageStats",
        "false",
        *STREAMLIT_THEME,
    ]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


def cmd_explain(a) -> int:
    if a.evidence:
        try:
            evidence = json.loads(Path(a.evidence).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"Could not read the evidence file {a.evidence}: {exc}", file=sys.stderr)
            return 1
    else:
        print("No --evidence file given; explaining the hiring_screening demo.")
        evidence = run_scenario(SCENARIOS["hiring_screening"]()).evidence
    return _print_explanation(evidence)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mitigate-your-bias",
        description="Measure group gaps in model decisions, apply a mitigation and write "
        "supporting evidence for EU AI Act Articles 10 and 15.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="{demo,run,app,explain}")

    d = sub.add_parser("demo", help="Run an example scenario (synthetic data) and write the report")
    d.add_argument("scenario", nargs="?", default="hiring_screening", choices=sorted(SCENARIOS))
    d.add_argument(
        "--out", default="mitigate_report", help="output folder (default: mitigate_report)"
    )
    d.add_argument("--explain", action="store_true", help="add a plain-language summary")
    d.set_defaults(func=cmd_demo)

    r = sub.add_parser("run", help="Analyse a CSV, mitigate and write the evidence report")
    r.add_argument("--input", required=True, help="CSV file")
    r.add_argument("--label", required=True, help="column with the true 0/1 outcome")
    r.add_argument(
        "--sensitive", required=True, help="protected attribute columns, comma-separated"
    )
    r.add_argument(
        "--pred",
        default=None,
        help="column with your model's 0/1 predictions (optional; a logistic regression is "
        "trained if omitted). The 'after' values always come from a logistic regression, "
        "not from your model.",
    )
    r.add_argument(
        "--intervention",
        choices=["assistive", "punitive"],
        default="assistive",
        help="does a positive decision help (assistive) or burden (punitive)?",
    )
    r.add_argument(
        "--equal-base-rates", action="store_true", help="outcome rates are similar across groups"
    )
    r.add_argument(
        "--out", default="mitigate_report", help="output folder (default: mitigate_report)"
    )
    r.add_argument("--explain", action="store_true", help="add a plain-language summary")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("app", help="Launch the Streamlit app")
    a.add_argument("--port", type=int, default=8501, help="port (default: 8501)")
    a.add_argument("--headless", action="store_true", help="do not open a browser")
    a.set_defaults(func=cmd_app)

    e = sub.add_parser(
        "explain", help="Plain-language summary of an evidence file (Azure OpenAI deployment)"
    )
    e.add_argument(
        "--evidence", default=None, help="evidence JSON from demo/run (default: hiring demo)"
    )
    e.set_defaults(func=cmd_explain)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
