"""Two demo scenarios and the shared end-to-end runner.

Each generator returns a :class:`Scenario`: features, ground-truth labels, protected
attributes and a few plain-language facts about the decision. The data carries a
deliberately injected bias, so a naive model trained on it is measurably unfair and
reweighing narrows the gap. Nothing here is real personal data: it is a reproducible
teaching fixture with a fixed seed.

    1. ``hiring_screening``: CV shortlisting. High-risk (Annex III(4)(a)), so Art. 10 and
       Art. 15 are mandatory. A benefit plus an equal-selection mandate selects
       demographic parity.
    2. ``travel_assistant``: who gets proactive help when a flight is disrupted. Not
       high-risk, so Art. 95 (voluntary codes of conduct) applies. Missing someone is the
       harm, so the tree selects equal opportunity.

The CLI, the examples and the Streamlit app all call :func:`run_scenario` or
:func:`analyze_frame`, so every surface shows the same computation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .detect import detect_bias, mitigate_and_assess
from .criteria import recommend_criterion


@dataclass
class Scenario:
    key: str
    title: str
    story: str                     # plain-language description of the use case
    decision_question: str         # the one question the model answers, in plain words
    bias_story: str                # what was injected, in one plain sentence
    ai_act_scope: str              # short scope label (high-risk, or voluntary)
    ai_act_note: str               # why that scope, and what still applies
    X: np.ndarray                  # feature matrix (n, d)
    y_true: np.ndarray             # binary ground-truth labels
    sensitive: dict                # {attr_name: array} — protected attributes
    feature_names: list            # column names for X
    favorable_label: int = 1       # which label is the "good" outcome for the person
    favorable_meaning: str = ""    # what the favorable outcome means to the person
    # The four plain facts the fairness tree needs:
    harm_type: str = "allocative"          # allocative | quality_of_service
    intervention: str = "assistive"        # assistive | punitive
    base_rates_differ: bool = True
    legal_context: Optional[str] = None
    # Presentation / provenance:
    method_label: str = ""                   # human label for the mitigation family
    method_why: str = ""                     # why this method suits this criterion
    dataset_id: str = ""
    model_id: str = ""
    seed: int = 0
    key_metrics: list = field(default_factory=list)   # metrics to spotlight in the UI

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
# Scenario 1 — CV screening / hiring shortlist   (HIGH-RISK · Annex III(4)(a))
# ---------------------------------------------------------------------------
def make_hiring_screening(seed: int = 7, n: int = 4000) -> Scenario:
    """A CV-screening model that shortlists job applicants.

    Being shortlisted is a **benefit** (``assistive``), and the employer works under an
    **equal-selection mandate** — so the fairness tree takes its *legal-mandate* branch and
    selects **demographic parity** (equal selection rates across groups, whatever the base
    rates). The classic pre-processing fix for a parity gap is **reweighing**
    (Kamiran & Calders 2012) — the tool's native, numpy-only mitigation.

    Injected bias: a *legitimate-looking proxy* — continuous-employment tenure, which is
    lower for people who took career breaks — leaks group membership, and past shortlisting
    under-selected those same people. A model fit on the raw data repeats both mistakes.
    """
    rng = np.random.default_rng(seed)

    sex = rng.choice(["male", "female"], size=n, p=[0.5, 0.5])
    age_group = rng.choice(["25-40", "41-60"], size=n, p=[0.55, 0.45])
    unpriv = (sex == "female") | (age_group == "25-40")

    skill = rng.normal(0, 1, n)              # assessed skill score
    experience = rng.normal(0, 1, n)         # relevant experience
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
        title="Hiring — CV screening",
        story=(
            "An employer uses a model to shortlist job applicants from their CVs. It scores "
            "an assessed skill signal, relevant experience, and how long the candidate has "
            "been continuously employed."
        ),
        decision_question="Should this applicant be shortlisted?",
        bias_story=(
            "Continuous-employment tenure looks like a fair signal, but it is lower for "
            "people who took career breaks — so it quietly leaks who they are, and past "
            "shortlisting already under-selected them."
        ),
        ai_act_scope="High-risk · Annex III(4)(a)",
        ai_act_note=(
            "Recruitment and selection of people is a listed high-risk use, so Art. 10 "
            "(data governance and bias) and Art. 15 (accuracy across subpopulations) are "
            "mandatory, and the evidence belongs in the Annex IV technical file."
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
        legal_context="EU non-discrimination; employment; representation / equal-selection mandate",
        method_label="Reweighing — pre-processing (Kamiran & Calders 2012)",
        method_why=(
            "Reweighing re-balances the training data so group and outcome become "
            "independent — the standard way to close a selection-rate (parity) gap, and it "
            "needs nothing but numpy."
        ),
        dataset_id="synthetic_hiring_v1",
        model_id="cv_screener",
        seed=seed,
        key_metrics=["demographic_parity_difference", "disparate_impact_ratio",
                     "equal_opportunity_difference"],
    )


# ---------------------------------------------------------------------------
# Scenario 2 — AI digital travel assistant   (NOT high-risk · voluntary, Art. 95)
# ---------------------------------------------------------------------------
def make_travel_assistant(seed: int = 21, n: int = 4000) -> Scenario:
    """An AI travel assistant that decides **who gets proactive help** when a flight is
    disrupted (auto-rebooking plus a callback from a human agent).

    Getting help is a **benefit** (``assistive``), so the harm that matters is the *missed*
    traveller — someone who needed help and never got offered it. That is a false negative,
    so the fairness tree selects **equal opportunity**: among the travellers who genuinely
    needed help, every group should be found at the same rate. This tool applies its one
    mitigation, **reweighing**, and the report shows how far the gap narrows.

    Injected bias: the assistant ranks need by **in-app engagement**. That looks sensible —
    engaged users really do signal need — but older travellers and non-native speakers phone
    the call centre instead of tapping in the app. Their engagement stays flat and low no
    matter how badly the trip is going, so the model overlooks exactly the travellers who
    find self-service hardest. The proxy is broken for the people who need help most.

    Fairness criteria cannot all hold at once when groups need help at different rates
    (Chouldechova 2017; Kleinberg 2016), so the report treats equal opportunity as the
    primary criterion and lists the rest as diagnostics.
    """
    rng = np.random.default_rng(seed)

    age_group = rng.choice(["under_60", "60_plus"], size=n, p=[0.7, 0.3])
    language = rng.choice(["native", "non_native"], size=n, p=[0.65, 0.35])
    # Travellers for whom self-service is hardest — they phone rather than tap.
    hard_to_self_serve = (age_group == "60_plus") | (language == "non_native")

    complexity = rng.normal(0, 1, n)   # multi-leg itinerary, tight connection
    severity = rng.normal(0, 1, n)     # how badly the flight is disrupted

    # Who *genuinely* needs proactive help: complex trip, severe disruption — and a little
    # more often the travellers who cannot easily rebook themselves.
    latent = 0.9 * complexity + 0.8 * severity + 0.6 * hard_to_self_serve
    y_true = (rng.random(n) < _sigmoid(latent - 0.3)).astype(int)

    # The broken proxy: in-app engagement tracks real need for self-servers, but sits flat
    # and low for the travellers who call instead — regardless of how bad their trip is.
    engagement = np.where(hard_to_self_serve,
                          -2.0 + 0.15 * latent,     # flat & low: they phone, they don't tap
                          1.5 * latent)             # genuinely informative
    engagement = engagement + rng.normal(0, 0.7, n)

    # The assistant only sees the itinerary partially, so the honest signals are noisy —
    # which is exactly why the model leans so hard on the engagement proxy.
    complexity_obs = complexity + rng.normal(0, 1.4, n)
    severity_obs = severity + rng.normal(0, 1.4, n)

    X = np.column_stack([complexity_obs, severity_obs, engagement])
    return Scenario(
        key="travel_assistant",
        title="Travel — AI trip-disruption assistant",
        story=(
            "A digital travel assistant helps travellers when a flight is cancelled or badly "
            "delayed. It predicts who needs proactive help — automatic rebooking plus a "
            "callback from a human agent — from the itinerary, how bad the disruption is, "
            "and how much the traveller engages in the app."
        ),
        decision_question="Should this traveller be offered proactive rebooking help?",
        bias_story=(
            "The assistant treats in-app engagement as a sign of need. But older travellers "
            "and non-native speakers phone the call centre instead of tapping in the app, so "
            "their engagement stays low however bad the trip is — and the model overlooks "
            "exactly the people who find self-service hardest."
        ),
        ai_act_scope="Not high-risk · voluntary (Art. 95)",
        ai_act_note=(
            "A consumer travel assistant is not an Annex III high-risk system, so Art. 10 "
            "and Art. 15 are not mandatory here. Art. 95 invites providers to apply those "
            "same requirements voluntarily through codes of conduct — which is what this "
            "evidence demonstrates. Art. 50 (tell people they are talking to an AI) and EU "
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
        method_label="Reweighing — pre-processing (Kamiran & Calders 2012)",
        method_why=(
            "Reweighing re-balances the training data so group and outcome become "
            "independent. It also lifts the share of travellers found in the groups that "
            "were overlooked, which is what equal opportunity asks for."
        ),
        dataset_id="synthetic_travel_v1",
        model_id="trip_disruption_assistant",
        seed=seed,
        key_metrics=["equal_opportunity_difference", "disparate_impact_ratio",
                     "predictive_parity_difference"],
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
    criterion: dict           # recommend_criterion(...).to_dict()
    baseline_evidence: dict   # detect_bias on the un-mitigated predictions
    mitigation: dict          # method / stage / citation / details
    accuracy_tradeoff: dict   # accuracy before/after + delta
    before_after: dict        # per-metric before/after/delta
    evidence: dict            # article-tagged evidence for the MITIGATED model
    scenario: Optional[Scenario] = None


def _estimator() -> LogisticRegression:
    # A plain baseline that accepts ``sample_weight`` in ``fit``, as reweighing needs.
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
    legal_context: Optional[str] = None,
    dataset_id: str = "unspecified",
    model_id: str = "unspecified",
    seed: Optional[int] = None,
    timestamp: Optional[str] = None,
    y_pred_before=None,
) -> RunResult:
    """Detect bias, apply reweighing, re-assess and assemble the evidence."""
    names = list(sensitive.keys())
    if y_pred_before is None:
        base = _estimator().fit(X, y_true)
        y_pred_before = base.predict(X)
    common = dict(
        attribute_names=names, favorable_label=favorable_label, harm_type=harm_type,
        intervention=intervention, base_rates_differ=base_rates_differ,
        legal_context=legal_context, dataset_id=dataset_id, model_id=model_id,
        seed=seed, timestamp=timestamp,
    )
    baseline = detect_bias(y_pred=y_pred_before, sensitive_features=sensitive,
                           y_true=y_true, **common)
    res = mitigate_and_assess(_estimator(), X, y_true, sensitive,
                              y_pred_before=y_pred_before, **common)
    crit = recommend_criterion(
        harm_type=harm_type, intervention=intervention,
        base_rates_differ=base_rates_differ, legal_context=legal_context,
    ).to_dict()
    return RunResult(
        title=title, criterion=crit, baseline_evidence=baseline,
        mitigation=res["mitigation"], accuracy_tradeoff=res["accuracy_tradeoff"],
        before_after=res["before_after"], evidence=res["evidence"],
    )


def run_scenario(scenario: Scenario, timestamp: Optional[str] = None) -> RunResult:
    """Run one of the example scenarios end to end."""
    s = scenario
    result = analyze(
        s.X, s.y_true, s.sensitive, title=s.title, favorable_label=s.favorable_label,
        harm_type=s.harm_type, intervention=s.intervention,
        base_rates_differ=s.base_rates_differ, legal_context=s.legal_context,
        dataset_id=s.dataset_id, model_id=s.model_id, seed=s.seed, timestamp=timestamp,
    )
    result.scenario = s
    return result


def analyze_frame(
    df: pd.DataFrame,
    label_col: str,
    sensitive_cols: Sequence[str],
    pred_col: Optional[str] = None,
    *,
    intervention: str = "assistive",
    base_rates_differ: bool = True,
    dataset_id: str = "uploaded_csv",
    timestamp: Optional[str] = None,
) -> RunResult:
    """Run the analysis on a table. Features are the numeric columns that are not the
    label, the prediction or a protected attribute. ``pred_col`` (optional) holds the
    existing model's predictions, used as the baseline instead of a fresh model."""
    for col in [label_col, *sensitive_cols, *([pred_col] if pred_col else [])]:
        if col not in df.columns:
            raise ValueError(f"column {col!r} not found; available: {list(df.columns)}")
    skip = {label_col, pred_col, *sensitive_cols}
    features = [c for c in df.select_dtypes("number").columns if c not in skip]
    if not features:
        raise ValueError("no numeric feature columns left once label, prediction and "
                         "sensitive columns are excluded")
    clean = df.dropna(subset=[label_col, *sensitive_cols, *features])
    if len(clean) < 20:
        raise ValueError("need at least 20 complete rows")
    y = clean[label_col].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise ValueError(f"label column {label_col!r} must hold 0/1 values")
    sensitive = {c: clean[c].astype(str).to_numpy() for c in sensitive_cols}
    y_pred = clean[pred_col].astype(int).to_numpy() if pred_col else None
    return analyze(
        clean[features].to_numpy(dtype=float), y, sensitive, title="Your data",
        intervention=intervention, base_rates_differ=base_rates_differ,
        dataset_id=dataset_id, model_id=pred_col or "logistic_regression_baseline",
        timestamp=timestamp, y_pred_before=y_pred,
    )
