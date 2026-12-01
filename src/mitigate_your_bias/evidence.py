"""Build a structured record of one fairness assessment.

The record holds the metrics, the criterion that was chosen and why, the values before and
after a mitigation, details needed to repeat the run, and the EU AI Act articles each metric
can inform. It can be attached to your own technical documentation. It does not replace that
documentation, and it does not show that a system complies with the Act.
"""

from __future__ import annotations

import hashlib
import platform
from datetime import datetime, timezone

import numpy as np

from . import __version__
from .criteria import evaluate_thresholds
from .metrics import METRIC_DEFS, FairnessResult

# The articles each metric can inform, taken from ``METRIC_DEFS`` in metrics.py so that the two
# cannot drift apart. The links are the authors' reading, not an official mapping.
ARTICLE_MAP = {name: list(defn["aiact"]) for name, defn in METRIC_DEFS.items() if defn.get("aiact")}


def _array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        if a is None:
            continue
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()[:16]


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def build_evidence(
    result: FairnessResult,
    criterion: dict | None = None,
    dataset_id: str = "unspecified",
    model_id: str = "unspecified",
    model_version: str = "unspecified",
    seed: int | None = None,
    thresholds: dict | None = None,
    baseline_metrics: dict | None = None,
    data_hash: str | None = None,
    timestamp: str | None = None,
) -> dict:
    """Assemble the evidence record for a single fairness assessment.

    ``criterion`` is the dict from ``criteria.recommend_criterion(...).to_dict()``.
    ``baseline_metrics`` (pre-mitigation) enables before/after deltas.
    ``timestamp``/``data_hash``/``seed`` are recorded for reproducibility; pass them in
    for deterministic output, otherwise a UTC timestamp is generated.
    """
    threshold_eval = evaluate_thresholds(result.metrics, thresholds)
    primary_metric = (criterion or {}).get("primary_metric")

    per_metric = []
    for name, value in result.metrics.items():
        defn = METRIC_DEFS.get(name, {})
        entry = {
            "metric": name,
            "value": value,
            "definition": defn.get("definition"),
            "citation": defn.get("citation"),
            "aiact_articles": ARTICLE_MAP.get(name, defn.get("aiact", [])),
            "is_primary_criterion": name == primary_metric,
        }
        if name in threshold_eval:
            entry.update({k: threshold_eval[name][k] for k in ("threshold", "passed", "direction")})
        if baseline_metrics and name in baseline_metrics:
            before = baseline_metrics[name]
            entry["baseline_value"] = before
            entry["delta"] = round(value - before, 4)
        per_metric.append(entry)

    passed = [m for m in per_metric if m.get("passed") is True]
    failed = [m for m in per_metric if m.get("passed") is False]
    primary_passed = next(
        (m["passed"] for m in per_metric if m["is_primary_criterion"] and "passed" in m), None
    )

    return {
        "schema": "mitigate-your-bias/compliance_evidence/v1",
        "generated_at": timestamp or _now_iso(),
        "tool": {"name": "mitigate-your-bias", "version": __version__},
        "subject": {
            "dataset_id": dataset_id,
            "model_id": model_id,
            "model_version": model_version,
        },
        "reproducibility": {
            "data_hash": data_hash or "unspecified",
            "seed": seed,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "metric_definitions_source": "METRIC_DEFS (see metrics.py)",
        },
        "protected_attributes": result.protected_attributes,
        "favorable_label": result.favorable_label,
        "fairness_criterion": criterion,
        "metrics": per_metric,
        "by_group": [g.to_dict() for g in result.by_group],
        "assessment": {
            "primary_criterion_passed": primary_passed,
            "metrics_passed": len(passed),
            "metrics_failed": len(failed),
            "failed_metrics": [m["metric"] for m in failed],
            "worst_group": result.worst_group,
            "reference_group": result.reference_group,
        },
        "aiact_links": {
            "mapping_basis": "authors' reading of the Act, not an official mapping",
            "Art. 10(2)(f), (g)": (
                "Group gaps were measured (point f)"
                + (
                    " and one mitigation was applied (point g)."
                    if baseline_metrics
                    else "; no mitigation is recorded here."
                )
            ),
            "Art. 15(1), (3)": (
                "Per-group accuracy and error rates are reported. They can inform the accuracy "
                "metrics declared in the instructions for use."
            ),
            "Annex IV": "This record can be attached to technical documentation.",
        },
        "notes": result.notes,
    }


def evidence_hash(y_pred, y_true=None, sensitive=None) -> str:
    """A short fingerprint of the predictions, outcomes and group labels, for the audit trail."""
    return _array_hash(y_pred, y_true, sensitive)


def to_markdown(evidence: dict) -> str:
    """Render the evidence record as a Markdown report."""
    s = evidence["subject"]
    repro = evidence["reproducibility"]
    lines = [
        "# Fairness evidence report",
        "",
        "This report supports your documentation. It does not show or grant compliance with "
        "the EU AI Act.",
        "",
        f"- **Model:** {s['model_id']}"
        + ("" if s["model_version"] == "unspecified" else f" (v{s['model_version']})"),
        f"- **Dataset:** {s['dataset_id']}",
        f"- **Generated:** {evidence['generated_at']}, tool version {evidence['tool']['version']}",
        f"- **Protected attributes:** {', '.join(evidence['protected_attributes'])}",
        f"- **Fingerprint of predictions, outcomes and groups:** `{repro['data_hash']}`, "
        f"seed {repro['seed']}",
        "",
    ]
    crit = evidence.get("fairness_criterion")
    if crit:
        lines += [
            f"## Fairness criterion: {crit.get('criterion')}",
            f"{crit.get('rationale')}  ",
            f"_Reference: {crit.get('reference')}_",
            f"> {crit.get('incompatibility_note')}",
            "",
        ]
    lines += [
        "## Metrics",
        "",
        "| Metric | Value | Threshold | Result | Change vs baseline | Linked articles |",
        "|---|---|---|---|---|---|",
    ]
    for m in evidence["metrics"]:
        delta = m.get("delta", "")
        thr = f"{m.get('direction','')} {m.get('threshold','')}" if "threshold" in m else "-"
        res = "pass" if m.get("passed") else ("fail" if m.get("passed") is False else "-")
        lines.append(
            f"| {m['metric']} | {m['value']} | {thr} | {res} | {delta} | "
            f"{', '.join(m['aiact_articles'])} |"
        )
    a = evidence["assessment"]
    lines += [
        "",
        "## Assessment",
        f"- Primary criterion passed: **{a['primary_criterion_passed']}**",
        f"- Metrics passed / failed: {a['metrics_passed']} / {a['metrics_failed']}",
        f"- Worst-served group: `{a['worst_group']}` (reference `{a['reference_group']}`)",
        "",
        "## Notes",
        "- Thresholds are defaults chosen by this tool. They are not legal limits.",
        "- The article links are the authors' reading of the Act, not an official mapping.",
        "- Values are computed on the rows provided, without a held-out split.",
    ]
    if any("baseline_value" in m for m in evidence["metrics"]):
        lines.append(
            "- Values after mitigation come from a small logistic regression trained on the "
            "numeric columns, not from your own model."
        )
    lines += [f"- {note}" for note in evidence.get("notes", [])]
    return "\n".join(lines)
