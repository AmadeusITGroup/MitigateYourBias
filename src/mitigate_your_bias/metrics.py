"""Group-fairness metrics, computed with numpy from predictions and protected attributes.

Every metric returns per-group values and a single gap between groups. Each metric also
carries a short definition, a citation and the EU AI Act articles it can inform (see
``METRIC_DEFS``), so the evidence report can show where each number comes from. The article
links are the authors' reading and not an official mapping; docs/metrics.md explains them.

Per-group rates are reported with Wilson score confidence intervals, so that the size of the
uncertainty in each group is visible next to the rate.

References
----------
- Statistical/Demographic parity: Dwork et al. 2012 (arXiv:1104.3913).
- Disparate impact and the four-fifths rule: Feldman et al. 2015 (arXiv:1412.3756).
- Equalized odds and equal opportunity: Hardt et al. 2016 (arXiv:1610.02413).
- Average-odds difference: Hardt et al. 2016 (arXiv:1610.02413), as operationalized by
  IBM AIF360 (Bellamy et al. 2018, arXiv:1810.01943).
- Predictive parity: Chouldechova 2017 (arXiv:1703.00056).
- Disaggregated evaluation: Mitchell et al. 2019 (arXiv:1810.03993).
- Wilson score interval: Wilson 1927, J. Am. Stat. Assoc. 22(158):209-212.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

# Metric definitions, citations and article links, shown in the evidence report. The article
# links are the authors' reading of where a metric can inform an obligation (docs/metrics.md).
METRIC_DEFS: dict[str, dict] = {
    "selection_rate": {
        "definition": "P(Y_hat = 1 | A = a): the positive-prediction rate per group.",
        "citation": "Dwork et al. 2012, arXiv:1104.3913",
        "aiact": ["Art. 10(2)(f)"],
    },
    "demographic_parity_difference": {
        "definition": "max_a selection_rate(a) - min_a selection_rate(a); 0 is parity.",
        "citation": "Dwork et al. 2012, arXiv:1104.3913",
        "aiact": ["Art. 10(2)(f)"],
    },
    "disparate_impact_ratio": {
        "definition": "min_a selection_rate(a) / max_a selection_rate(a); "
        "the default threshold of 0.8 comes from the US four-fifths rule.",
        "citation": "Feldman et al. 2015, arXiv:1412.3756",
        "aiact": ["Art. 10(2)(f)"],
    },
    "equalized_odds_difference": {
        "definition": "max(|TPR_a - TPR_b|, |FPR_a - FPR_b|) across groups; 0 is parity.",
        "citation": "Hardt et al. 2016, arXiv:1610.02413",
        "aiact": ["Art. 10(2)(f)", "Art. 15(3)"],
    },
    "equal_opportunity_difference": {
        "definition": "max_a TPR(a) - min_a TPR(a); equal true-positive rates.",
        "citation": "Hardt et al. 2016, arXiv:1610.02413",
        "aiact": ["Art. 10(2)(f)", "Art. 15(3)"],
    },
    "predictive_parity_difference": {
        "definition": "max_a PPV(a) - min_a PPV(a); equal precision across groups.",
        "citation": "Chouldechova 2017, arXiv:1703.00056",
        "aiact": ["Art. 10(2)(f)", "Art. 15(3)"],
    },
    "accuracy_difference": {
        "definition": "max_a accuracy(a) - min_a accuracy(a); "
        "accuracy reported separately for each group.",
        "citation": "Mitchell et al. 2019, arXiv:1810.03993 (disaggregated evaluation)",
        "aiact": ["Art. 10(2)(f)", "Art. 15(3)"],
    },
    "average_odds_difference": {
        "definition": "0.5 * [(FPR_unpriv - FPR_priv) + (TPR_unpriv - TPR_priv)] vs the "
        "reference (privileged) group; signed, 0 is parity.",
        "citation": "Hardt et al. 2016, arXiv:1610.02413; "
        "AIF360 (Bellamy et al. 2018, arXiv:1810.01943)",
        "aiact": ["Art. 10(2)(f)", "Art. 15(3)"],
    },
    "calibration_difference": {
        "definition": "max_a cal(a) - min_a cal(a) where cal(a) = P(Y_hat=1|A=a) - P(Y=1|A=a); "
        "spread of the per-group gap between predicted and observed positive rate (coarse).",
        "citation": "Coarse check, not calibration in the sense of Kleinberg et al. 2016",
        "aiact": ["Art. 10(2)(f)"],
    },
}

# 95% two-sided normal quantile, used for the Wilson score confidence intervals.
_Z_95 = 1.959963985


def _wilson_ci(k: int, n: int, z: float = _Z_95) -> list | None:
    """Wilson (1927) score confidence interval for a binomial proportion k/n.

    Preferred over the normal (Wald) interval for small n and extreme p because it stays
    within [0, 1] and does not collapse to a zero-width interval when p is 0 or 1. Returns
    ``[lower, upper]`` rounded to 4 dp, or ``None`` when n == 0.

        center = (p + z^2/2n) / (1 + z^2/n)
        margin = z/(1 + z^2/n) * sqrt( p(1-p)/n + z^2/(4n^2) )

    Reference: Wilson 1927, J. Am. Stat. Assoc. 22(158):209-212.
    """
    if n <= 0:
        return None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return [round(lo, 4), round(hi, 4)]


@dataclass
class GroupResult:
    group: str
    n: int
    selection_rate: float
    tpr: float | None = None
    fpr: float | None = None
    fnr: float | None = None
    ppv: float | None = None
    accuracy: float | None = None
    base_rate: float | None = None  # P(Y = 1 | A = a); observed favorable rate
    calibration: float | None = None  # selection_rate - base_rate (calibration gap)
    # Wilson score 95% intervals per rate: {rate_name: [lower, upper]}.
    confidence_intervals: dict | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class FairnessResult:
    metrics: dict[str, float]  # scalar disparities
    by_group: list[GroupResult]
    protected_attributes: list[str]
    favorable_label: int = 1
    worst_group: str | None = None
    reference_group: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "protected_attributes": self.protected_attributes,
            "favorable_label": self.favorable_label,
            "metrics": self.metrics,
            "by_group": [g.to_dict() for g in self.by_group],
            "worst_group": self.worst_group,
            "reference_group": self.reference_group,
            "notes": self.notes,
        }


def _as_int_array(a, name: str) -> np.ndarray:
    arr = np.asarray(a)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional")
    return arr


def _group_labels(sensitive, attr_names: Sequence[str] | None) -> tuple[np.ndarray, list[str]]:
    """Normalize sensitive features (1D, 2D array, or dict) to a single string label per
    row (intersectional when more than one attribute is supplied)."""
    if isinstance(sensitive, dict):
        names = list(sensitive.keys())
        cols = [np.asarray(v) for v in sensitive.values()]
    else:
        arr = np.asarray(sensitive)
        if arr.ndim == 1:
            cols = [arr]
            names = list(attr_names) if attr_names else ["group"]
        else:
            cols = [arr[:, i] for i in range(arr.shape[1])]
            names = list(attr_names) if attr_names else [f"attr{i}" for i in range(arr.shape[1])]
    if len(names) != len(cols):
        raise ValueError("attribute names length must match number of sensitive columns")
    labels = np.array(
        [" & ".join(f"{n}={c[i]}" for n, c in zip(names, cols)) for i in range(len(cols[0]))]
    )
    return labels, names


def compute_metrics(
    y_pred,
    sensitive_features,
    y_true=None,
    attribute_names: Sequence[str] | None = None,
    favorable_label: int = 1,
    reference_group: str | None = None,
    min_group_size: int = 1,
) -> FairnessResult:
    """Compute group-fairness metrics.

    ``sensitive_features`` may be a 1D array, a 2D array (columns = attributes, giving
    intersectional groups), or a dict ``{attr_name: values}``. If ``y_true`` is provided,
    error-based metrics (equalized odds, equal opportunity, predictive parity, accuracy
    disaggregation) are added; otherwise only selection-rate metrics are computed.
    """
    y_pred = _as_int_array(y_pred, "y_pred")
    labels, names = _group_labels(sensitive_features, attribute_names)
    if len(labels) != len(y_pred):
        raise ValueError("sensitive_features and y_pred length mismatch")
    yt = _as_int_array(y_true, "y_true") if y_true is not None else None
    if yt is not None and len(yt) != len(y_pred):
        raise ValueError("y_true and y_pred length mismatch")

    fav = favorable_label
    groups = sorted(set(labels))
    results: list[GroupResult] = []
    notes: list[str] = []
    for g in groups:
        mask = labels == g
        n = int(mask.sum())
        if n < min_group_size:
            notes.append(f"group {g!r} has n={n} < min_group_size={min_group_size}; excluded")
            continue
        gp = y_pred[mask]
        n_sel = int(np.sum(gp == fav))
        sel = n_sel / n
        gr = GroupResult(group=g, n=n, selection_rate=round(sel, 4))
        ci = {"selection_rate": _wilson_ci(n_sel, n)}
        if yt is not None:
            gt = yt[mask]
            pos = gt == fav
            neg = ~pos
            pred_pos = gp == fav
            tp = int(np.sum(pred_pos & pos))
            fp = int(np.sum(pred_pos & neg))
            fn = int(np.sum(~pred_pos & pos))
            n_pos = int(pos.sum())
            n_neg = int(neg.sum())
            n_correct = int(np.sum(gp == gt))
            gr.tpr = round(tp / n_pos, 4) if n_pos else None
            gr.fnr = round(fn / n_pos, 4) if n_pos else None
            gr.fpr = round(fp / n_neg, 4) if n_neg else None
            gr.ppv = round(tp / (tp + fp), 4) if (tp + fp) else None
            gr.accuracy = round(n_correct / n, 4)
            # Coarse check: predicted positive rate against the observed positive rate.
            gr.base_rate = round(n_pos / n, 4)
            gr.calibration = round(sel - n_pos / n, 4)
            ci["tpr"] = _wilson_ci(tp, n_pos)
            ci["fpr"] = _wilson_ci(fp, n_neg)
            ci["ppv"] = _wilson_ci(tp, tp + fp)
            ci["accuracy"] = _wilson_ci(n_correct, n)
        gr.confidence_intervals = {k: v for k, v in ci.items() if v is not None}
        results.append(gr)

    if not results:
        raise ValueError("no groups met min_group_size")

    def _spread(vals: list[float | None]) -> float | None:
        v = [x for x in vals if x is not None]
        return round(max(v) - min(v), 4) if len(v) >= 2 else None

    # Resolve the privileged/reference group *before* the ratio metrics, so disparate
    # impact is measured directionally (four-fifths rule compares each protected group to
    # the privileged group), rather than as an anonymous min/max.
    by_group_name = {g.group: g for g in results}
    ref = reference_group if reference_group in by_group_name else None
    if ref is None:
        ref = max(results, key=lambda g: g.selection_rate).group
    ref_group = by_group_name[ref]
    worst = min(results, key=lambda g: g.selection_rate).group

    sel_rates = [g.selection_rate for g in results]
    metrics: dict[str, float] = {}
    metrics["demographic_parity_difference"] = round(max(sel_rates) - min(sel_rates), 4)
    # Directional disparate impact: worst selection rate over any group relative to the
    # privileged (reference) group's rate (Feldman et al. 2015). >= 0.8 passes four-fifths.
    ref_sel = ref_group.selection_rate
    if ref_sel > 0:
        metrics["disparate_impact_ratio"] = round(min(sel_rates) / ref_sel, 4)
    else:
        metrics["disparate_impact_ratio"] = 0.0

    if yt is not None:
        eo_tpr = _spread([g.tpr for g in results])
        eo_fpr = _spread([g.fpr for g in results])
        if eo_tpr is not None and eo_fpr is not None:
            metrics["equalized_odds_difference"] = round(max(eo_tpr, eo_fpr), 4)
        if eo_tpr is not None:
            metrics["equal_opportunity_difference"] = eo_tpr
        pp = _spread([g.ppv for g in results])
        if pp is not None:
            metrics["predictive_parity_difference"] = pp
        acc = _spread([g.accuracy for g in results])
        if acc is not None:
            metrics["accuracy_difference"] = acc
        # Average-odds difference vs. the privileged group (AIF360 convention): the mean of
        # the TPR gap and the FPR gap. For >2 groups, report the group with the largest
        # absolute deviation (signed). Reduces to the standard priv/unpriv value for 2 groups.
        aod = None
        if ref_group.tpr is not None and ref_group.fpr is not None:
            for g in results:
                if g.group == ref or g.tpr is None or g.fpr is None:
                    continue
                val = 0.5 * ((g.fpr - ref_group.fpr) + (g.tpr - ref_group.tpr))
                if aod is None or abs(val) > abs(aod):
                    aod = val
        if aod is not None:
            metrics["average_odds_difference"] = round(aod, 4)
        cal = _spread([g.calibration for g in results])
        if cal is not None:
            metrics["calibration_difference"] = cal

    return FairnessResult(
        metrics=metrics,
        by_group=results,
        protected_attributes=names,
        favorable_label=fav,
        worst_group=worst,
        reference_group=ref,
        notes=notes,
    )
