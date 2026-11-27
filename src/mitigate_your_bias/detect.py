"""High-level orchestration: detect bias, mitigate it, and produce compliance evidence."""
from __future__ import annotations

import copy
from typing import Optional, Sequence

import numpy as np

from .criteria import recommend_criterion
from .evidence import build_evidence, evidence_hash
from .metrics import FairnessResult, _group_labels, compute_metrics
from .mitigation import reweighing


def detect_bias(
    y_pred,
    sensitive_features,
    y_true=None,
    attribute_names: Optional[Sequence[str]] = None,
    favorable_label: int = 1,
    dataset_id: str = "unspecified",
    model_id: str = "unspecified",
    model_version: str = "unspecified",
    seed: Optional[int] = None,
    thresholds: Optional[dict] = None,
    harm_type: str = "allocative",
    intervention: str = "assistive",
    base_rates_differ: bool = True,
    legal_context: Optional[str] = None,
    baseline_metrics: Optional[dict] = None,
    timestamp: Optional[str] = None,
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
    attribute_names: Optional[Sequence[str]] = None,
    favorable_label: int = 1,
    harm_type: str = "allocative",
    intervention: str = "assistive",
    base_rates_differ: bool = True,
    legal_context: Optional[str] = None,
    dataset_id: str = "unspecified",
    model_id: str = "unspecified",
    seed: Optional[int] = None,
    timestamp: Optional[str] = None,
    y_pred_before=None,
) -> dict:
    """Fit a baseline, refit it with reweighing, and re-assess.

    ``estimator`` must expose sklearn-style ``fit(X, y, sample_weight=...)`` and ``predict``.
    ``y_pred_before`` optionally supplies the existing model's predictions as the baseline;
    otherwise the baseline is ``estimator`` fitted without weights.
    Returns the mitigation metadata, the accuracy trade-off, per-metric before/after values
    and the evidence record for the mitigated model.
    """
    if y_pred_before is None:
        base = copy.deepcopy(estimator)
        base.fit(X, y_true)
        y_pred_before = base.predict(X)
    y_pred_before = np.asarray(y_pred_before)

    mr = reweighing(
        y_true, sensitive_features, attribute_names=attribute_names, favorable_label=favorable_label
    )
    refit = copy.deepcopy(estimator)
    refit.fit(X, y_true, sample_weight=mr.sample_weight)
    y_pred_after = np.asarray(refit.predict(X))

    before = compute_metrics(
        y_pred_before, sensitive_features, y_true,
        attribute_names=attribute_names, favorable_label=favorable_label,
    )
    after = compute_metrics(
        y_pred_after, sensitive_features, y_true,
        attribute_names=attribute_names, favorable_label=favorable_label,
    )
    yt = np.asarray(y_true)
    acc_before = round(float(np.mean(y_pred_before == yt)), 4)
    acc_after = round(float(np.mean(y_pred_after == yt)), 4)
    crit = recommend_criterion(
        harm_type=harm_type,
        intervention=intervention,
        base_rates_differ=base_rates_differ,
        legal_context=legal_context,
    ).to_dict()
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
            "details": mr.details,
        },
        "accuracy_tradeoff": {
            "accuracy_before": acc_before,
            "accuracy_after": acc_after,
            "delta": round(acc_after - acc_before, 4),
        },
        "before_after": compare(before, after),
        "evidence": evidence,
    }
