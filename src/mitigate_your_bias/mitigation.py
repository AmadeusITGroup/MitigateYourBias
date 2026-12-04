"""Bias mitigation: two small, numpy-only methods, picked by the fairness criterion.

- ``reweighing`` (Kamiran & Calders 2012), pre-processing. Gives each training row a weight
  so that group and outcome become independent. Used for demographic parity.
- ``group_thresholds`` (a simplified version of Hardt et al. 2016), post-processing. Picks
  one decision threshold per group so that every group finds the same share of the people
  who deserve a favorable outcome. Used for equal opportunity and equalized odds. For
  equalized odds it matches true-positive rates only; false-positive rates are reported but
  not targeted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import _group_labels


@dataclass
class MitigationResult:
    method: str
    stage: str
    citation: str
    sample_weight: np.ndarray | None = None
    details: dict | None = None


def reweighing(
    y_true, sensitive_features, attribute_names=None, favorable_label: int = 1
) -> MitigationResult:
    """Compute Kamiran & Calders (2012) reweighing sample weights.

    Weight(group g, label c) = P(A=g) * P(Y=c) / P(A=g, Y=c). Pass the returned
    ``sample_weight`` to ``estimator.fit(X, y, sample_weight=...)``.
    """
    y = np.asarray(y_true)
    labels, names = _group_labels(sensitive_features, attribute_names)
    if len(labels) != len(y):
        raise ValueError("sensitive_features and y_true length mismatch")
    n = len(y)
    weights = np.ones(n, dtype=float)
    for g in set(labels):
        for c in set(y.tolist()):
            in_g = labels == g
            in_c = y == c
            joint = np.sum(in_g & in_c)
            if joint == 0:
                continue
            expected = (np.sum(in_g) / n) * (np.sum(in_c) / n)
            weights[in_g & in_c] = expected / (joint / n)
    return MitigationResult(
        method="reweighing",
        stage="preprocessing",
        citation="Kamiran & Calders 2012, KAIS",
        sample_weight=weights,
        details={
            "protected_attributes": names,
            "favorable_label": favorable_label,
            "weight_range": [round(float(weights.min()), 4), round(float(weights.max()), 4)],
        },
    )


def group_thresholds(
    scores, y_true, sensitive_features, attribute_names=None, favorable_label: int = 1
) -> MitigationResult:
    """Choose one score threshold per group so true-positive rates match.

    The target is the overall true-positive rate at the default 0.5 threshold. Groups are
    the intersections of the protected attributes. Returns the per-group thresholds and
    ``predict(scores, sensitive_features)`` in ``details``.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y_true) == favorable_label
    labels, names = _group_labels(sensitive_features, attribute_names)
    if not y.any():
        raise ValueError("no favorable labels in y_true; cannot equalise true-positive rates")
    target = float(np.mean(s[y] >= 0.5))
    thresholds: dict = {}
    for g in sorted(set(labels)):
        pos = s[(labels == g) & y]
        if len(pos) == 0:
            thresholds[g] = 0.5
        else:
            thresholds[g] = float(np.quantile(pos, 1.0 - target, method="lower"))
    return MitigationResult(
        method="group_thresholds",
        stage="postprocessing",
        citation="Hardt et al. 2016, arXiv:1610.02413",
        details={
            "protected_attributes": names,
            "favorable_label": favorable_label,
            "target_true_positive_rate": round(target, 4),
            "thresholds": {g: round(t, 4) for g, t in thresholds.items()},
            "_cut": thresholds,
        },
    )


def apply_group_thresholds(
    result: MitigationResult, scores, sensitive_features, attribute_names=None
):
    """Turn scores into 0/1 predictions using the per-group thresholds."""
    labels, _ = _group_labels(sensitive_features, attribute_names)
    cut = result.details["_cut"]
    t = np.array([cut.get(g, 0.5) for g in labels])
    return (np.asarray(scores, dtype=float) >= t).astype(int)
