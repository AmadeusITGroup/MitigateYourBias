"""Fairness criterion selection.

Demographic parity, equalized odds and predictive parity cannot all hold at the same time
unless base rates are equal across groups or the classifier is perfect (Chouldechova 2017,
arXiv:1703.00056; Kleinberg et al. 2016, arXiv:1609.05807). This module therefore asks a few
plain questions about the decision, picks one primary criterion, and records the reason so
that the choice can be read and challenged in the report.
"""

from __future__ import annotations

from dataclasses import dataclass

# Criteria -> the primary disparity metric that operationalizes them.
CRITERION_METRIC = {
    "demographic_parity": "demographic_parity_difference",
    "equal_opportunity": "equal_opportunity_difference",
    "equalized_odds": "equalized_odds_difference",
    "predictive_parity": "predictive_parity_difference",
}

INCOMPATIBILITY = (
    "Demographic parity, equalized odds and predictive parity cannot all hold at the same "
    "time unless base rates are equal across groups or the classifier is perfect "
    "(Chouldechova 2017; Kleinberg et al. 2016). One primary criterion is therefore chosen "
    "and the other metrics are reported as diagnostics. The choice is a policy decision."
)


@dataclass
class CriterionRecommendation:
    criterion: str
    primary_metric: str
    rationale: str
    reference: str
    incompatibility_note: str = INCOMPATIBILITY

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def recommend_criterion(
    harm_type: str = "allocative",
    intervention: str = "assistive",
    base_rates_differ: bool = True,
    legal_context: str | None = None,
) -> CriterionRecommendation:
    """Recommend a fairness criterion from the decision's structure.

    Parameters
    ----------
    harm_type: "allocative" (a resource/opportunity is granted or withheld) or
        "quality_of_service" (the system works better for some groups).
    intervention: "punitive" (the positive prediction leads to a burden, e.g. audit,
        arrest, denial) or "assistive" (the positive prediction confers a benefit, e.g.
        a loan, an interview).
    base_rates_differ: whether the favorable-outcome base rate differs across groups.
    legal_context: optional free text (e.g. "EU non-discrimination, hiring").

    The questions are asked in this order, which follows the fairness tree used by Aequitas
    and the impossibility results above:

    1. **A stated equal-selection requirement** (found in ``legal_context``) -> demographic
       parity: the organisation has said that selection rates should match across groups,
       whatever the base rates. This is a policy input, not a general legal rule.
    2. **Base rates do not differ** -> demographic parity: the impossibility result
       dissolves when base rates are equal, so parity is achievable without trading off the
       error-based criteria (Chouldechova 2017; Kleinberg et al. 2016).
    3. **Quality-of-service harm** (the system simply works worse for some groups) ->
       equalized odds: equalize the *error rates* so that the system works about as well
       for every group.
    4. **Allocative harm** -> branch on who bears the error cost:
       - punitive intervention -> equalized odds (false positives -> a wrongful burden);
       - assistive intervention -> equal opportunity (false negatives -> a denied benefit);
       - otherwise -> equalized odds (both error types carry harm).
    """
    ctx = (legal_context or "").lower()
    if "quota" in ctx or "representation" in ctx or "equal selection" in ctx:
        return CriterionRecommendation(
            "demographic_parity",
            CRITERION_METRIC["demographic_parity"],
            "An equal-selection requirement is stated for this decision, so demographic parity "
            "is used: selection rates should match across groups regardless of base rates.",
            "Dwork et al. 2012, arXiv:1104.3913",
        )

    if not base_rates_differ:
        return CriterionRecommendation(
            "demographic_parity",
            CRITERION_METRIC["demographic_parity"],
            "Base rates are comparable across groups, so the impossibility result dissolves "
            "and demographic parity is achievable without sacrificing the error-based "
            "criteria.",
            "Dwork et al. 2012, arXiv:1104.3913",
        )

    if harm_type == "quality_of_service":
        return CriterionRecommendation(
            "equalized_odds",
            CRITERION_METRIC["equalized_odds"],
            "Quality-of-service harm means the system performs unequally across groups; "
            "equalized odds equalizes both error rates so that the system works about as well "
            "for every group.",
            "Hardt et al. 2016, arXiv:1610.02413",
        )

    # Allocative harm with differing base rates: choose by the dominant error cost.
    if intervention == "punitive":
        return CriterionRecommendation(
            "equalized_odds",
            CRITERION_METRIC["equalized_odds"],
            "Punitive allocative decisions make false positives especially harmful; "
            "equalized odds bounds both false-positive and false-negative disparities.",
            "Hardt et al. 2016, arXiv:1610.02413",
        )

    if intervention == "assistive":
        return CriterionRecommendation(
            "equal_opportunity",
            CRITERION_METRIC["equal_opportunity"],
            "Assistive allocative decisions make false negatives (denying a deserving "
            "individual) the primary harm; equal opportunity equalizes true-positive rates "
            "across groups.",
            "Hardt et al. 2016, arXiv:1610.02413",
        )

    return CriterionRecommendation(
        "equalized_odds",
        CRITERION_METRIC["equalized_odds"],
        "Default for allocative decisions with differing base rates: bound error-rate "
        "disparities while remaining compatible with a predictive model.",
        "Hardt et al. 2016, arXiv:1610.02413",
    )


# Default pass thresholds, chosen by this tool and not taken from any law. Difference metrics
# pass when they are at or below the value; the ratio passes when it is at or above it.
# The 0.8 ratio is the US "four-fifths rule" (29 CFR 1607.4(D)); the 0.1 values are rules of
# thumb. Callers can pass their own thresholds. See docs/metrics.md.
DEFAULT_THRESHOLDS = {
    "demographic_parity_difference": 0.1,
    "equal_opportunity_difference": 0.1,
    "equalized_odds_difference": 0.1,
    "predictive_parity_difference": 0.1,
    "accuracy_difference": 0.1,
    "average_odds_difference": 0.1,  # signed metric, compared by magnitude
    "calibration_difference": 0.1,
    "disparate_impact_ratio": 0.8,  # US four-fifths rule, passes when >= 0.8
}

# Metrics that can take either sign (a gap in either direction is a gap): tested by magnitude.
SIGNED_METRICS = frozenset({"average_odds_difference"})


def evaluate_thresholds(
    metrics: dict[str, float], thresholds: dict[str, float] | None = None
) -> dict[str, dict]:
    """Compare each metric to its pass threshold. ``disparate_impact_ratio`` passes when
    >= threshold; all difference metrics pass when <= threshold (by magnitude for signed
    metrics such as ``average_odds_difference``)."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    out: dict[str, dict] = {}
    for name, value in metrics.items():
        if name not in th:
            continue
        limit = th[name]
        if name == "disparate_impact_ratio":
            passed, direction = value >= limit, ">="
        elif name in SIGNED_METRICS:
            passed, direction = abs(value) <= limit, "abs <="
        else:
            passed, direction = value <= limit, "<="
        out[name] = {
            "value": value,
            "threshold": limit,
            "passed": bool(passed),
            "direction": direction,
        }
    return out
