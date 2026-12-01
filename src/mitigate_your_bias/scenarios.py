"""Two demo scenarios and the shared end-to-end runner.

Each generator returns a :class:`Scenario`: features, ground-truth labels, protected
attributes and a few plain-language facts about the decision. The data carries a
deliberately injected bias, so a naive model trained on it is measurably unfair and
a mitigation narrows the gap. The data is synthetic: it is generated with a fixed seed and
contains no real personal data.

    1. ``hiring_screening``: CV shortlisting, a use case listed as high-risk in Annex
       III(4)(a). The scenario assumes the employer has set an equal-selection target, so
       the criterion is demographic parity.
    2. ``travel_assistant``: who gets proactive help when a flight is disrupted. Not a listed
       high-risk use; Art. 95 encourages voluntary codes of conduct. Missing someone is the
       harm, so the criterion is equal opportunity.

The CLI, the examples and the Streamlit app all call :func:`run_scenario` or
:func:`analyze_frame`, so every surface shows the same computation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .criteria import recommend_criterion
from .detect import detect_bias, mitigate_and_assess


@dataclass
class Scenario:
    key: str
    title: str
    story: str  # plain-language description of the use case
    decision_question: str  # the one question the model answers, in plain words
    bias_story: str  # what was injected, in one plain sentence
    ai_act_scope: str  # short scope label (high-risk, or voluntary)
    ai_act_note: str  # why that scope, and what still applies
    X: np.ndarray  # feature matrix (n, d)
    y_true: np.ndarray  # binary ground-truth labels
    sensitive: dict  # {attr_name: array}, the protected attributes
    feature_names: list  # column names for X
    favorable_label: int = 1  # which label is the "good" outcome for the person
    favorable_meaning: str = ""  # what the favorable outcome means to the person
    # The four plain facts the fairness tree needs:
    harm_type: str = "allocative"  # allocative | quality_of_service
    intervention: str = "assistive"  # assistive | punitive
    base_rates_differ: bool = True
    legal_context: str | None = None
    # Presentation / provenance:
    method_label: str = ""  # human label for the mitigation family
    method_why: str = ""  # why this method suits this criterion
    dataset_id: str = ""
    model_id: str = ""
    seed: int = 0
    key_metrics: list = field(default_factory=list)  # metrics to spotlight in the UI

    @property
    def attribute_names(self) -> list:
        return list(self.sensitive.keys())

    def to_frame(self) -> pd.DataFrame:
        """The scenario as a table: features, protected attributes and the label."""
        df = pd.DataFrame(self.X, columns=self.feature_names)
        for name, values in self.sensitive.items():
            df[name] = values
        df["y_true"] = self.y_true
        return df


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Scenario 1: CV screening / hiring shortlist (high-risk use case, Annex III(4)(a))
# ---------------------------------------------------------------------------
def make_hiring_screening(seed: int = 7, n: int = 4000) -> Scenario:
    """A CV-screening model that shortlists job applicants.

    Being shortlisted is a **benefit** (``assistive``), and the employer works under an
    **equal-selection target** (a premise of this scenario, not a general legal rule), so the
    fairness tree selects **demographic parity** (equal selection rates across groups, whatever
    the base rates). A common pre-processing fix for a parity gap is **reweighing**
    (Kamiran & Calders 2012), which this package implements with numpy only.

    Injected bias: a *legitimate-looking proxy*, continuous-employment tenure. It is lower
    for people who took career breaks, so it leaks group membership, and past shortlisting
    under-selected those same people. A model fit on the raw data repeats both mistakes.
    """
    rng = np.random.default_rng(seed)

    sex = rng.choice(["male", "female"], size=n, p=[0.5, 0.5])
    age_group = rng.choice(["25-40", "41-60"], size=n, p=[0.55, 0.45])
    unpriv = (sex == "female") | (age_group == "25-40")

    skill = rng.normal(0, 1, n)  # assessed skill score
    experience = rng.normal(0, 1, n)  # relevant experience
    # Proxy: continuous-employment tenure. Career breaks (more common in the unprivileged
    # intersections) depress it, so it correlates with the protected attribute.
    tenure = rng.normal(0, 1, n) - 0.9 * unpriv

    # Historical hiring bias: the recorded "shortlisted" label under-counted the
    # unprivileged group at equal merit (label bias), and the model can also lean on the
    # tenure proxy (feature bias).
    latent = 0.9 * skill + 0.7 * experience + 0.4 * tenure - 1.1 * unpriv
    y_true = (rng.random(n) < _sigmoid(latent)).astype(int)

    X = np.column_stack([skill, experience, tenure])
    return Scenario(
        key="hiring_screening",
        title="Hiring: CV screening",
        story=(
            "An employer uses a model to shortlist job applicants from their CVs. It scores "
            "an assessed skill signal, relevant experience, and how long the candidate has "
            "been continuously employed."
        ),
        decision_question="Should this applicant be shortlisted?",
        bias_story=(
            "Continuous-employment tenure looks like a fair signal, but it is lower for "
            "people who took career breaks, so it quietly leaks who they are, and past "
            "shortlisting already under-selected them."
        ),
        ai_act_scope="High-risk use case, Annex III(4)(a)",
        ai_act_note=(
            "Recruitment and selection of people is listed as a high-risk use case, so Art. 10 "
            "(data and data governance) and Art. 15 (accuracy, robustness and cybersecurity) "
            "apply to it. The evidence can be attached to the Annex IV technical documentation."
        ),
        X=X,
        y_true=y_true,
        sensitive={"sex": sex, "age_group": age_group},
        feature_names=["skill_z", "experience_z", "tenure_z"],
        favorable_label=1,
        favorable_meaning="shortlisted",
        harm_type="allocative",
        intervention="assistive",
        base_rates_differ=True,
        legal_context="employment; the employer set a representation target for equal selection",
        method_label="Reweighing, pre-processing (Kamiran & Calders 2012)",
        method_why=(
            "Reweighing re-balances the training data so group and outcome become "
            "independent. It is a common way to narrow a selection-rate (parity) gap, and it "
            "needs nothing but numpy."
        ),
        dataset_id="synthetic_hiring_v1",
        model_id="cv_screener",
        seed=seed,
        key_metrics=[
            "demographic_parity_difference",
            "disparate_impact_ratio",
            "equal_opportunity_difference",
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 2: AI digital travel assistant (not a listed high-risk use; Art. 95 applies)
# ---------------------------------------------------------------------------
def make_travel_assistant(seed: int = 21, n: int = 4000) -> Scenario:
    """An AI travel assistant that decides **who gets proactive help** when a flight is
    disrupted (auto-rebooking plus a callback from a human agent).

    Getting help is a **benefit** (``assistive``), so the harm that matters is the *missed*
    traveller, someone who needed help and never got offered it. That is a false negative,
    so the fairness tree selects **equal opportunity**: among the travellers who genuinely
    needed help, every group should be found at the same rate. The mitigation is
    **per-group thresholds**, which set the bar so each group is found at the same rate.

    Injected bias: the assistant ranks need by **in-app engagement**. That looks sensible,
    because engaged users really do signal need, but older travellers and non-native speakers
    phone the call centre instead of tapping in the app. Their engagement stays flat and low no
    matter how badly the trip is going, so the model overlooks exactly the travellers who
    find self-service hardest. The proxy is broken for the people who need help most.

    Fairness criteria cannot all hold at once when groups need help at different rates
    (Chouldechova 2017; Kleinberg et al. 2016), so the report treats equal opportunity as the
    primary criterion and lists the rest as diagnostics.
    """
    rng = np.random.default_rng(seed)

    age_group = rng.choice(["under_60", "60_plus"], size=n, p=[0.7, 0.3])
    language = rng.choice(["native", "non_native"], size=n, p=[0.65, 0.35])
    # Travellers for whom self-service is hardest: they phone rather than tap.
    hard_to_self_serve = (age_group == "60_plus") | (language == "non_native")

    complexity = rng.normal(0, 1, n)  # multi-leg itinerary, tight connection
    severity = rng.normal(0, 1, n)  # how badly the flight is disrupted

    # Who *genuinely* needs proactive help: complex trip, severe disruption, and a little
    # more often the travellers who cannot easily rebook themselves.
    latent = 0.9 * complexity + 0.8 * severity + 0.6 * hard_to_self_serve
    y_true = (rng.random(n) < _sigmoid(latent - 0.3)).astype(int)

    # The broken proxy: in-app engagement tracks real need for self-servers, but sits flat
    # and low for the travellers who call instead, regardless of how bad their trip is.
    engagement = np.where(
        hard_to_self_serve,
        -2.0 + 0.15 * latent,  # flat & low: they phone, they don't tap
        1.5 * latent,
    )  # genuinely informative
    engagement = engagement + rng.normal(0, 0.7, n)

    # The assistant only sees the itinerary partially, so the honest signals are noisy,
    # which is exactly why the model leans so hard on the engagement proxy.
    complexity_obs = complexity + rng.normal(0, 1.4, n)
    severity_obs = severity + rng.normal(0, 1.4, n)

    X = np.column_stack([complexity_obs, severity_obs, engagement])
    return Scenario(
        key="travel_assistant",
        title="Travel: AI trip-disruption assistant",
        story=(
            "A digital travel assistant helps travellers when a flight is cancelled or badly "
            "delayed. It predicts who needs proactive help (automatic rebooking plus a "
            "callback from a human agent) from the itinerary, how bad the disruption is, "
            "and how much the traveller engages in the app."
        ),
        decision_question="Should this traveller be offered proactive rebooking help?",
        bias_story=(
            "The assistant treats in-app engagement as a sign of need. But older travellers "
            "and non-native speakers phone the call centre instead of tapping in the app, so "
            "their engagement stays low however bad the trip is, and the model overlooks "
            "exactly the people who find self-service hardest."
        ),
        ai_act_scope="Not a listed high-risk use, voluntary codes of conduct (Art. 95)",
        ai_act_note=(
            "A consumer travel assistant is not listed as an Annex III high-risk use case, so "
            "Art. 10 and Art. 15 do not apply to it directly. Art. 95 encourages codes of "
            "conduct for applying such requirements voluntarily, and this evidence can support "
            "one. Art. 50 (telling people they are interacting with an AI system) and EU "
            "non-discrimination law apply regardless."
        ),
        X=X,
        y_true=y_true,
        sensitive={"age_group": age_group, "language": language},
        feature_names=["itinerary_complexity", "disruption_severity", "in_app_engagement"],
        favorable_label=1,
        favorable_meaning="offered proactive help",
        harm_type="allocative",
        intervention="assistive",
        base_rates_differ=True,
        legal_context="consumer service; EU non-discrimination; accessibility",
        method_label="Group thresholds, post-processing (simplified from Hardt et al. 2016)",
        method_why=(
            "Equal opportunity is about who gets found among those who need help. One "
            "decision threshold per group fixes that directly, after training, without "
            "retraining the model."
        ),
        dataset_id="synthetic_travel_v1",
        model_id="trip_disruption_assistant",
        seed=seed,
        key_metrics=[
            "equal_opportunity_difference",
            "disparate_impact_ratio",
            "predictive_parity_difference",
        ],
    )


SCENARIOS = {
    "hiring_screening": make_hiring_screening,
    "travel_assistant": make_travel_assistant,
}


# ---------------------------------------------------------------------------
# Shared runner
# ---------------------------------------------------------------------------
@dataclass
class RunResult:
    title: str
    criterion: dict  # recommend_criterion(...).to_dict()
    baseline_evidence: dict  # detect_bias on the un-mitigated predictions
    mitigation: dict  # method / stage / citation / details
    accuracy_tradeoff: dict  # accuracy before/after + delta
    before_after: dict  # per-metric before/after/delta
    evidence: dict  # article-tagged evidence for the MITIGATED model
    scenario: Scenario | None = None


def _estimator() -> LogisticRegression:
    # A plain baseline: accepts ``sample_weight`` (reweighing) and gives scores (thresholds).
    return LogisticRegression(max_iter=1000)


def analyze(
    X,
    y_true,
    sensitive: dict,
    *,
    title: str,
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
) -> RunResult:
    """Detect bias, mitigate, re-assess and assemble the evidence."""
    names = list(sensitive.keys())
    if y_pred_before is None:
        base = _estimator().fit(X, y_true)
        y_pred_before = base.predict(X)
    common = {
        "attribute_names": names,
        "favorable_label": favorable_label,
        "harm_type": harm_type,
        "intervention": intervention,
        "base_rates_differ": base_rates_differ,
        "legal_context": legal_context,
        "dataset_id": dataset_id,
        "model_id": model_id,
        "seed": seed,
        "timestamp": timestamp,
    }
    baseline = detect_bias(
        y_pred=y_pred_before, sensitive_features=sensitive, y_true=y_true, **common
    )
    res = mitigate_and_assess(
        _estimator(), X, y_true, sensitive, y_pred_before=y_pred_before, **common
    )
    crit = recommend_criterion(
        harm_type=harm_type,
        intervention=intervention,
        base_rates_differ=base_rates_differ,
        legal_context=legal_context,
    ).to_dict()
    return RunResult(
        title=title,
        criterion=crit,
        baseline_evidence=baseline,
        mitigation=res["mitigation"],
        accuracy_tradeoff=res["accuracy_tradeoff"],
        before_after=res["before_after"],
        evidence=res["evidence"],
    )


def run_scenario(scenario: Scenario, timestamp: str | None = None) -> RunResult:
    """Run one of the example scenarios end to end."""
    s = scenario
    result = analyze(
        s.X,
        s.y_true,
        s.sensitive,
        title=s.title,
        favorable_label=s.favorable_label,
        harm_type=s.harm_type,
        intervention=s.intervention,
        base_rates_differ=s.base_rates_differ,
        legal_context=s.legal_context,
        dataset_id=s.dataset_id,
        model_id=s.model_id,
        seed=s.seed,
        timestamp=timestamp,
    )
    result.scenario = s
    return result


def analyze_frame(
    df: pd.DataFrame,
    label_col: str,
    sensitive_cols: Sequence[str],
    pred_col: str | None = None,
    *,
    intervention: str = "assistive",
    base_rates_differ: bool = True,
    dataset_id: str = "uploaded_csv",
    timestamp: str | None = None,
) -> RunResult:
    """Run the analysis on a table. Features are the numeric columns that are not the
    label, the prediction or a protected attribute. ``pred_col`` (optional) holds your
    model's predictions, used for the "before" values. The "after" values always come from
    a logistic regression trained on the numeric columns, and all values are computed on the
    rows given, without a held-out split."""
    for col in [label_col, *sensitive_cols, *([pred_col] if pred_col else [])]:
        if col not in df.columns:
            raise ValueError(
                f"Column {col!r} was not found in the file. Available columns: "
                f"{', '.join(map(str, df.columns))}."
            )
    skip = {label_col, pred_col, *sensitive_cols}
    features = [c for c in df.select_dtypes("number").columns if c not in skip]
    if not features:
        raise ValueError(
            "No numeric feature columns are left once the outcome, prediction and "
            "protected columns are set aside. Please add at least one numeric column."
        )
    clean = df.dropna(subset=[label_col, *sensitive_cols, *features])
    if len(clean) < 20:
        raise ValueError(
            f"At least 20 complete rows are needed to compare groups; this file has "
            f"{len(clean)} after removing rows with missing values."
        )
    y = clean[label_col].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise ValueError(
            f"The outcome column {label_col!r} should contain only 0 and 1. Please check the "
            "file or choose another column."
        )
    sensitive = {c: clean[c].astype(str).to_numpy() for c in sensitive_cols}
    y_pred = clean[pred_col].astype(int).to_numpy() if pred_col else None
    return analyze(
        clean[features].to_numpy(dtype=float),
        y,
        sensitive,
        title="Your data",
        intervention=intervention,
        base_rates_differ=base_rates_differ,
        dataset_id=dataset_id,
        model_id=pred_col or "logistic_regression_baseline",
        timestamp=timestamp,
        y_pred_before=y_pred,
    )
