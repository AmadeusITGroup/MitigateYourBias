"""Bias mitigation: one method, kept deliberately simple.

Reweighing (Kamiran & Calders 2012) is a pre-processing step that needs only numpy.
It gives each training row a weight so that group membership and the outcome become
statistically independent, which narrows selection-rate gaps before the model is fitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .metrics import _group_labels


@dataclass
class MitigationResult:
    method: str
    stage: str
    citation: str
    sample_weight: Optional[np.ndarray] = None
    details: Optional[dict] = None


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
