"""Turn fairness results into structured EU AI Act compliance evidence.

This is the layer no existing OSS fairness tool provides: it packages metrics,
the criterion choice and its justification, before/after mitigation deltas, intersectional
breakdowns, and full reproducibility metadata into a single artifact tagged to specific
AI Act articles — ready to drop into the Annex IV technical file (Art. 11).

Articles covered: Art. 10 (data governance / bias examination), Art. 15 (accuracy &
robustness, incl. consistent performance across subpopulations), feeding Art. 9 (risk
management), Art. 11 + Annex IV (technical documentation), Art. 12 (logging), Art. 72
(post-market monitoring).
"""

from __future__ import annotations

import hashlib
import platform
from datetime import datetime, timezone

import numpy as np

from . import __version__
from .criteria import evaluate_thresholds
from .metrics import METRIC_DEFS, FairnessResult

# Which article each reported metric primarily evidences. Derived from the single canonical
# source (``METRIC_DEFS`` in metrics.py) so the two cannot drift apart.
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
    """Assemble the compliance-evidence record for a single fairness assessment.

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
        "aiact_coverage": {
            "Art. 10 (data governance & bias)": "examined",
            "Art. 15 (accuracy & robustness across subpopulations)": (
                "examined"
                if any("Art. 15" in m["aiact_articles"] for m in per_metric)
                else "not_covered"
            ),
            "Annex IV (technical documentation)": "this record is an input artifact",
        },
        "notes": result.notes,
    }


def evidence_hash(y_pred, y_true=None, sensitive=None) -> str:
    """Convenience: stable short hash of the evaluation inputs, for the audit trail."""
    return _array_hash(y_pred, y_true, sensitive)


def to_markdown(evidence: dict) -> str:
    """Render the evidence as a human-readable Markdown section for the technical file."""
    s = evidence["subject"]
    lines = [
        "# Bias & Fairness Compliance Evidence",
        "",
        f"- **Model:** {s['model_id']}"
        + ("" if s["model_version"] == "unspecified" else f" (v{s['model_version']})"),
        f"- **Dataset:** {s['dataset_id']}",
        f"- **Generated:** {evidence['generated_at']} · tool {evidence['tool']['version']}",
        f"- **Protected attributes:** {', '.join(evidence['protected_attributes'])}",
        f"- **Data hash:** `{evidence['reproducibility']['data_hash']}` "
        f"· seed {evidence['reproducibility']['seed']}",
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
        "| Metric | Value | Threshold | Pass | Δ vs baseline | Articles |",
        "|---|---|---|---|---|---|",
    ]
    for m in evidence["metrics"]:
        delta = m.get("delta", "")
        thr = f"{m.get('direction','')} {m.get('threshold','')}" if "threshold" in m else "—"
        pas = "✅" if m.get("passed") else ("❌" if m.get("passed") is False else "—")
        lines.append(
            f"| {m['metric']} | {m['value']} | {thr} | {pas} | {delta} | "
            f"{', '.join(m['aiact_articles'])} |"
        )
    a = evidence["assessment"]
    lines += [
        "",
        "## Assessment",
        f"- Primary criterion passed: **{a['primary_criterion_passed']}**",
        f"- Metrics passed / failed: {a['metrics_passed']} / {a['metrics_failed']}",
        f"- Worst-served group: `{a['worst_group']}` (reference `{a['reference_group']}`)",
    ]
    return "\n".join(lines)
