"""High-level orchestration: detect bias, mitigate it, and produce compliance evidence."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np

from .criteria import recommend_criterion
from .evidence import build_evidence, evidence_hash
from .metrics import FairnessResult, _group_labels, compute_metrics
from .mitigation import apply_group_thresholds, group_thresholds, reweighing


def detect_bias(
    y_pred,
    sensitive_features,
    y_true=None,
    attribute_names: Sequence[str] | None = None,
    favorable_label: int = 1,
    dataset_id: str = "unspecified",
    model_id: str = "unspecified",
    model_version: str = "unspecified",
    seed: int | None = None,
    thresholds: dict | None = None,
    harm_type: str = "allocative",
    intervention: str = "assistive",
    base_rates_differ: bool = True,
    legal_context: str | None = None,
    baseline_metrics: dict | None = None,
    timestamp: str | None = None,
) -> dict:
    """Compute fairness metrics, recommend a criterion and return AI Act evidence."""
    result = compute_metrics(
        y_pred=y_pred,
        sensitive_features=sensitive_features,
        y_true=y_true,
        attribute_names=attribute_names,
        favorable_label=favorable_label,
    )
    crit = recommend_criterion(
        harm_type=harm_type,
        intervention=intervention,
        base_rates_differ=base_rates_differ,
        legal_context=legal_context,
    ).to_dict()
    sens_labels, _ = _group_labels(sensitive_features, attribute_names)
    return build_evidence(
        result,
        criterion=crit,
        dataset_id=dataset_id,
        model_id=model_id,
        model_version=model_version,
        seed=seed,
        thresholds=thresholds,
        baseline_metrics=baseline_metrics,
        data_hash=evidence_hash(y_pred, y_true, sens_labels),
        timestamp=timestamp,
    )


def compare(before: FairnessResult, after: FairnessResult) -> dict:
    """Metric-by-metric before/after comparison."""
    out = {}
    for name, after_val in after.metrics.items():
        if name in before.metrics:
            b = before.metrics[name]
            out[name] = {"before": b, "after": after_val, "delta": round(after_val - b, 4)}
    return out


def mitigate_and_assess(
    estimator,
    X,
    y_true,
    sensitive_features,
    attribute_names: Sequence[str] | None = None,
    favorable_label: int = 1,
    harm_type: str = "allocative",
    intervention: str = "assistive",
    base_rates_differ: bool = True,
    legal_context: str | None = None,
    dataset_id: str = "unspecified",
    model_id: str = "unspecified",
    seed: int | None = None,
    timestamp: str | None = None,
    y_pred_before=None,
) -> dict:
    """Fit a baseline, mitigate, and re-assess.

    The method follows the fairness criterion: ``demographic_parity`` and
    ``predictive_parity`` use reweighing (refit with sample weights); ``equal_opportunity``
    and ``equalized_odds`` use per-group thresholds (needs ``predict_proba``).
    ``y_pred_before`` optionally supplies an existing model's predictions as the baseline.
    Returns the mitigation metadata, the accuracy trade-off, per-metric before/after values
    and the evidence record for the mitigated model.
    """
    crit = recommend_criterion(
        harm_type=harm_type,
        intervention=intervention,
        base_rates_differ=base_rates_differ,
        legal_context=legal_context,
    ).to_dict()
    base = copy.deepcopy(estimator).fit(X, y_true)
    if y_pred_before is None:
        y_pred_before = base.predict(X)
    y_pred_before = np.asarray(y_pred_before)

    if crit["criterion"] in ("equal_opportunity", "equalized_odds"):
        scores = base.predict_proba(X)[:, 1]
        mr = group_thresholds(
            scores,
            y_true,
            sensitive_features,
            attribute_names=attribute_names,
            favorable_label=favorable_label,
        )
        y_pred_after = apply_group_thresholds(mr, scores, sensitive_features, attribute_names)
    else:
        mr = reweighing(
            y_true,
            sensitive_features,
            attribute_names=attribute_names,
            favorable_label=favorable_label,
        )
        refit = copy.deepcopy(estimator)
        refit.fit(X, y_true, sample_weight=mr.sample_weight)
        y_pred_after = np.asarray(refit.predict(X))
    details = {k: v for k, v in (mr.details or {}).items() if not k.startswith("_")}

    before = compute_metrics(
        y_pred_before,
        sensitive_features,
        y_true,
        attribute_names=attribute_names,
        favorable_label=favorable_label,
    )
    after = compute_metrics(
        y_pred_after,
        sensitive_features,
        y_true,
        attribute_names=attribute_names,
        favorable_label=favorable_label,
    )
    yt = np.asarray(y_true)
    acc_before = round(float(np.mean(y_pred_before == yt)), 4)
    acc_after = round(float(np.mean(y_pred_after == yt)), 4)
    sens_labels, _ = _group_labels(sensitive_features, attribute_names)
    evidence = build_evidence(
        after,
        criterion=crit,
        dataset_id=dataset_id,
        model_id=model_id,
        seed=seed,
        baseline_metrics=before.metrics,
        data_hash=evidence_hash(y_pred_after, y_true, sens_labels),
        timestamp=timestamp,
    )
    return {
        "mitigation": {
            "method": mr.method,
            "stage": mr.stage,
            "citation": mr.citation,
            "details": details,
        },
        "accuracy_tradeoff": {
            "accuracy_before": acc_before,
            "accuracy_after": acc_after,
            "delta": round(acc_after - acc_before, 4),
        },
        "before_after": compare(before, after),
        "evidence": evidence,
    }
