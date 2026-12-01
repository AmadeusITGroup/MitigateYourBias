"""Streamlit app for MitigateYourBias. Start it with ``mitigate-your-bias app``."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from mitigate_your_bias import __version__
from mitigate_your_bias.evidence import to_markdown
from mitigate_your_bias.llm_client import credentials_available, explain_evidence, model_name
from mitigate_your_bias.scenarios import SCENARIOS, analyze_frame, run_scenario

st.set_page_config(page_title="MitigateYourBias", layout="wide")
st.title("MitigateYourBias")
st.caption(
    f"Version {__version__}. Measure group gaps in decisions, apply a mitigation and write "
    "supporting evidence for EU AI Act Articles 10 and 15."
)


def show_result(run) -> None:
    """Before/after table, accuracy trade-off and the headline verdict."""
    a = run.evidence["assessment"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Criterion", run.criterion["criterion"].replace("_", " "))
    c2.metric(
        "Accuracy", run.accuracy_tradeoff["accuracy_after"], delta=run.accuracy_tradeoff["delta"]
    )
    c3.metric("Primary criterion passed", str(a["primary_criterion_passed"]))
    st.write(run.criterion["rationale"])
    m = run.mitigation
    st.write(f"**Mitigation:** {m['method']} ({m['stage']}), {m['citation']}")
    primary = run.criterion["primary_metric"]
    rows = [
        {
            "metric": k + (" (primary)" if k == primary else ""),
            "before": v["before"],
            "after": v["after"],
            "change": v["delta"],
        }
        for k, v in run.before_after.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(
        "The primary criterion is marked. For difference metrics lower is better. For "
        "disparate_impact_ratio higher is better. The default thresholds (0.1 for differences, "
        "0.8 for the ratio) are chosen by this tool and are not legal limits."
    )


tab_demo, tab_data, tab_mitigate, tab_evidence = st.tabs(
    ["Demo", "Your data", "Mitigate", "Evidence and explain"]
)

# --- Tab 1: Demo -----------------------------------------------------------
with tab_demo:
    st.subheader("Try an example scenario")
    st.caption(
        "The example scenarios use synthetic data generated with a fixed seed. "
        "They contain no real personal data."
    )
    key = st.selectbox("Scenario", sorted(SCENARIOS), key="scenario")
    scenario = SCENARIOS[key]()
    st.write(scenario.story)
    st.info(f"**Bias injected on purpose:** {scenario.bias_story}")
    st.write(f"**AI Act scope:** {scenario.ai_act_scope}. {scenario.ai_act_note}")
    if st.button("Run demo", type="primary"):
        st.session_state["run"] = run_scenario(scenario)
    run = st.session_state.get("run")
    if run is not None and run.scenario is not None and run.scenario.key == key:
        show_result(run)

# --- Tab 2: Your data ------------------------------------------------------
with tab_data:
    st.subheader("Load a table of decisions")
    source = st.radio(
        "Source",
        ["Sample CSV (synthetic hiring data)", "Upload a CSV"],
        horizontal=True,
        help="The sample is generated data with no personal information. "
        "An uploaded file is read locally and is not sent anywhere.",
    )
    df = None
    if source.startswith("Sample"):
        df = SCENARIOS["hiring_screening"]().to_frame()
    else:
        up = st.file_uploader("CSV with a 0/1 outcome column and protected columns", type="csv")
        if up is not None:
            try:
                df = pd.read_csv(up)
            except (ValueError, pd.errors.ParserError) as exc:
                st.error(f"Could not read the CSV: {exc}")
    if df is not None:
        st.dataframe(df.head(10), use_container_width=True)
        cols = list(df.columns)
        label = st.selectbox(
            "Outcome column (0/1)", cols, index=cols.index("y_true") if "y_true" in cols else 0
        )
        default_sens = [c for c in ("sex", "age_group") if c in cols]
        sensitive = st.multiselect("Protected attribute columns", cols, default=default_sens)
        pred = st.selectbox(
            "Your model's predictions (optional)",
            ["(none)"] + cols,
            help="The 'before' values describe your model. The 'after' values describe a "
            "logistic regression trained on the numeric columns, so the accuracy change also "
            "reflects the change of model.",
        )
        intervention = st.radio(
            "A positive decision is",
            ["assistive", "punitive"],
            horizontal=True,
            help="assistive = a benefit, punitive = a burden",
        )
        st.session_state["cfg"] = {
            "df": df,
            "label": label,
            "sensitive": sensitive,
            "pred": None if pred == "(none)" else pred,
            "intervention": intervention,
        }
        if sensitive and label in df:
            st.write("**Favorable-outcome rate per group** (a first look at the gap):")
            st.dataframe(
                df.groupby(sensitive)[label].mean().round(3).reset_index(), hide_index=True
            )

# --- Tab 3: Mitigate -------------------------------------------------------
with tab_mitigate:
    st.subheader("Apply the mitigation to your data")
    cfg = st.session_state.get("cfg")
    if not cfg:
        st.info("Load data in the **Your data** tab first.")
    elif not cfg["sensitive"]:
        st.warning("Please pick at least one protected attribute column in the **Your data** tab.")
    elif st.button("Detect and mitigate", type="primary"):
        try:
            st.session_state["run"] = analyze_frame(
                cfg["df"],
                cfg["label"],
                cfg["sensitive"],
                cfg["pred"],
                intervention=cfg["intervention"],
            )
        except ValueError as exc:
            st.error(str(exc))
    run = st.session_state.get("run")
    if cfg and cfg["sensitive"] and run is not None and run.title == "Your data":
        show_result(run)

# --- Tab 4: Evidence and explain -------------------------------------------
with tab_evidence:
    st.subheader("Evidence report")
    run = st.session_state.get("run")
    if run is None:
        st.info("Run the demo or mitigate your data first.")
    else:
        report = to_markdown(run.evidence)
        st.markdown(report)
        d1, d2 = st.columns(2)
        d1.download_button("Download report (.md)", report, "report.md", "text/markdown")
        d2.download_button(
            "Download evidence (.json)",
            json.dumps(run.evidence, indent=2, ensure_ascii=False),
            "evidence.json",
            "application/json",
        )
        st.subheader("Plain-language summary")
        if not credentials_available():
            st.caption(
                "Optional. Add Azure OpenAI credentials to a .env file "
                "(see .env.example) to enable it. Only aggregate values are sent, never rows."
            )
        elif st.button(f"Explain with {model_name()}"):
            with st.spinner("Waiting for the explanation..."):
                text = explain_evidence(run.evidence)
            st.write(
                text or "The explanation service did not answer. The report above is complete."
            )
