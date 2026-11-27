"""Industrial AI dashboard — educational AI4I 2020 portfolio prototype."""
from pathlib import Path
from datetime import datetime, timezone
import json
import math

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title="Industrial AI | Predictive Maintenance", page_icon="⚙️", layout="wide")
ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "v3_portable_artifacts"
MODEL_PATH = ARTIFACTS / "maintenance_model.joblib"
NATIVE_PATH = ARTIFACTS / "xgboost_model.json"
FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
DERIVED = ["Mechanical power [W]", "Temperature difference [K]", "Wear-torque interaction [min Nm]"]

def prepare_features(data, engineered=True):
    out = data[FEATURES].copy()
    if engineered:
        out[DERIVED[0]] = out[FEATURES[4]] * out[FEATURES[3]] * (2 * math.pi / 60)
        out[DERIVED[1]] = out[FEATURES[2]] - out[FEATURES[1]]
        out[DERIVED[2]] = out[FEATURES[5]] * out[FEATURES[4]]
    return out

def explain_xgboost(pipeline, data, engineered, expected_score):
    """Exact native TreeSHAP on the same transformed row used for prediction."""
    from xgboost import DMatrix, XGBClassifier
    estimator = pipeline.named_steps["model"]
    if not isinstance(estimator, XGBClassifier):
        raise ValueError("Local TreeSHAP is enabled for XGBoost classifiers only.")
    if list(estimator.classes_) != [0, 1]:
        raise ValueError("Expected binary classes 0 and 1.")
    prep = pipeline.named_steps["preprocessing"]
    prepared = prepare_features(data, engineered)
    transformed = prep.transform(prepared)
    names = list(prep.get_feature_names_out())
    booster = estimator.get_booster()
    if transformed.shape != (1, len(names)) or booster.num_features() != len(names):
        raise ValueError("Unexpected transformed feature dimensions.")
    # Preserve feature ordering and missing-value handling from the fitted pipeline.
    matrix = DMatrix(transformed, missing=estimator.missing, feature_names=booster.feature_names)
    try:
        iteration_range = (0, estimator.best_iteration + 1)
    except AttributeError:
        iteration_range = (0, 0)
    contrib = np.asarray(booster.predict(matrix, pred_contribs=True,
                                       approx_contribs=False, iteration_range=iteration_range), dtype=float)
    if contrib.shape != (1, len(names) + 1) or not np.isfinite(contrib).all():
        raise ValueError("Unexpected SHAP output.")
    raw = float(booster.predict(matrix, output_margin=True, iteration_range=iteration_range)[0])
    baseline = float(contrib[0, -1])
    reconstructed = baseline + math.fsum(contrib[0, :-1])
    sigmoid = lambda x: math.exp(-abs(x)) / (1 + math.exp(-abs(x))) if x < 0 else 1 / (1 + math.exp(-abs(x)))
    if not math.isclose(reconstructed, raw, rel_tol=1e-5, abs_tol=1e-4):
        raise ValueError("SHAP additivity check failed.")
    score = sigmoid(reconstructed)
    if not math.isclose(score, expected_score, rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError("Reconstructed SHAP score does not match submitted prediction.")
    groups = dict.fromkeys(FEATURES + (DERIVED if engineered else []), 0.)
    for name, value in zip(names, contrib[0, :-1]):
        prefix, original = str(name).split("__", 1)
        key = "Type" if prefix == "categorical" and original.startswith("Type_") else original
        if key not in groups:
            raise ValueError(f"Unrecognized transformed feature: {name}")
        groups[key] += float(value)
    rows = []
    for feature, value in groups.items():
        observed = prepared.iloc[0][feature]
        rows.append({"Feature": feature, "Observed value": str(observed) if feature == "Type" else f"{float(observed):,.2f}",
                     "SHAP contribution": value, "Direction": "Raises score" if value > 0 else "Lowers score" if value < 0 else "Neutral"})
    table = pd.DataFrame(rows)
    table = table.iloc[np.argsort(-table["SHAP contribution"].abs().to_numpy(), kind="stable")].reset_index(drop=True)
    return table, baseline, reconstructed, score

FIELDS = ["quality", "air", "process", "rpm", "torque", "wear"]
PRESETS = {"Moderate example": ("M", 300., 310., 1500, 40., 50),
           "Demanding example": ("M", 300., 310., 1400, 65., 220),
           "Reset": ("M", 300., 310., 1500, 40., 120)}

st.markdown('''<style>
.block-container {max-width: 1260px; padding-top: 2.2rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {border: 1px solid rgba(128,145,165,.28); padding: 14px 16px; border-radius: 12px;}
.industrial-header {background: linear-gradient(115deg,#122338,#203e55); border: 1px solid #395770; border-radius: 16px; padding: 24px 28px; margin-bottom: 20px; color: #f1f5f9;}
.industrial-header h1 {color: #f1f5f9; font-size: clamp(1.7rem,3vw,2.5rem); padding: 0; margin: 6px 0; line-height: 1.15;}
.industrial-header p {color: #c5d5e4; margin: 0;}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="industrial-header"><p>INDUSTRIAL AI &nbsp; / &nbsp; PORTFOLIO PROJECT</p><h1>Predictive Maintenance Dashboard</h1><p>Machine failure classification · AI4I 2020 synthetic dataset</p></div>''', unsafe_allow_html=True)

@st.cache_resource
def load_bundle(path, modified, native_modified):
    # Only load artifacts generated by your own trusted notebook.
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        raise ValueError(f"scikit-learn mismatch: trained with {bundle.get('sklearn_version')}, installed {sklearn.__version__}.")
    if bundle.get("model_format") == "xgboost-json":
        from xgboost import XGBClassifier
        from sklearn.pipeline import Pipeline
        import hashlib
        if not NATIVE_PATH.is_file():
            raise FileNotFoundError("Missing xgboost_model.json in v3_portable_artifacts.")
        if hashlib.sha256(NATIVE_PATH.read_bytes()).hexdigest() != bundle["native_sha256"]:
            raise ValueError("XGBoost JSON does not match the exported model bundle.")
        estimator = XGBClassifier()
        estimator.load_model(str(NATIVE_PATH))
        bundle["pipeline"] = Pipeline([("preprocessing", bundle["preprocessing"]), ("model", estimator)])
    return bundle

if not MODEL_PATH.is_file():
    st.error("Model file not found. Extract maintenance_v3_portable.zip beside this script; keep the v3_portable_artifacts folder.")
    st.stop()
try:
    bundle = load_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns, NATIVE_PATH.stat().st_mtime_ns if NATIVE_PATH.is_file() else None)
    if bundle.get("sklearn_version") != sklearn.__version__:
        raise ValueError(f"scikit-learn mismatch: trained with {bundle.get('sklearn_version')}, installed {sklearn.__version__}.")
    model = bundle["pipeline"]
    if bundle.get("feature_schema") != "physics-v1":
        raise ValueError("Expected the V2 training feature schema.")
    engineered = bool(bundle["engineered"])
    run_id = bundle["run_id"]
    threshold = float(bundle["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid decision threshold.")
    if list(bundle["features"]) != FEATURES:
        raise ValueError("Model feature schema does not match the dashboard.")
    positive_index = list(model.classes_).index(1)
    model_name = str(bundle["model_name"])
except Exception as exc:
    st.error(f"Unable to load compatible model: {exc}")
    st.stop()

if st.session_state.get("model_run") != run_id:
    st.session_state.model_run = run_id
    st.session_state.history = []
    st.session_state.last_result = None

if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
for key, value in zip(FIELDS, PRESETS["Reset"]):
    if key not in st.session_state:
        st.session_state[key] = value

def set_preset(name):
    for key, value in zip(FIELDS, PRESETS[name]):
        st.session_state[key] = value

def clear_history():
    st.session_state.history = []
    st.session_state.last_result = None

def gauge(score, limit, alert):
    color = "#ef5350" if alert else "#2fb5a0"
    angle = math.pi * (1 - limit)
    x1, y1 = 150 + 102 * math.cos(angle), 134 - 102 * math.sin(angle)
    x2, y2 = 150 + 126 * math.cos(angle), 134 - 126 * math.sin(angle)
    # SVG contains only numeric values and fixed labels/colors, never user HTML.
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -16 300 206" width="450" height="309" font-family="Arial, sans-serif" role="img" aria-label="Failure model score {score:.1%}; threshold {limit:.1%}">
    <rect y="-16" width="300" height="206" rx="12" fill="#142438"/>
    <text x="150" y="-1" text-anchor="middle" fill="#c4d4e5" font-size="10">FAILURE MODEL SCORE</text>
    <path d="M 36 134 A 114 114 0 0 1 264 134" pathLength="100" fill="none" stroke="#36485c" stroke-width="17" stroke-linecap="round"/>
    <path d="M 36 134 A 114 114 0 0 1 264 134" pathLength="100" fill="none" stroke="{color}" stroke-width="17" stroke-dasharray="{score*100:.4f} 100" opacity="{1 if score>0 else 0}"/>
    <line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="#f6c86a" stroke-width="3"/>
    <text x="150" y="105" text-anchor="middle" fill="#f1f5f9" font-size="38" font-weight="700">{score:.1%}</text>
    <text x="150" y="126" text-anchor="middle" fill="{color}" font-size="12" font-weight="700">{'FAILURE ALERT' if alert else 'NO ALERT'}</text>
    <text x="36" y="155" text-anchor="middle" fill="#c4d4e5" font-size="10">0%</text><text x="264" y="155" text-anchor="middle" fill="#c4d4e5" font-size="10">100%</text>
    <text x="150" y="177" text-anchor="middle" fill="#f6c86a" font-size="11">Threshold marker: {limit:.1%}</text></svg>'''

with st.sidebar:
    st.header("Model information")
    st.write(model_name)
    st.metric("Decision threshold", f"{threshold:.1%}")
    st.caption("Selected using validation F2 and a 50% precision target (if feasible).")
    st.caption(f"scikit-learn {sklearn.__version__}")
    st.caption("Physics-derived features enabled" if engineered else "Original six features (reference model)")
    st.divider()
    st.write("**Project scope**")
    st.caption("Synthetic data · Offline classification · Not a production monitoring system.")
    st.markdown("[AI4I 2020 dataset (UCI)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)")

dashboard, explainability, performance, history, about = st.tabs(["Dashboard", "Explainable AI (SHAP)", "Model insights", "Prediction history", "About"])
with dashboard:
    st.subheader("Operating conditions")
    st.caption("Enter a hypothetical operating scenario or load one of the two demonstration examples.")
    for col, name in zip(st.columns(3), PRESETS):
        col.button(name, on_click=set_preset, args=(name,), use_container_width=True)
    with st.form("operating_conditions"):
        left, right = st.columns(2)
        with left:
            st.selectbox("Product quality", ["L", "M", "H"], key="quality", format_func=lambda x: {"L":"L – Low", "M":"M – Medium", "H":"H – High"}[x])
            st.number_input("Air temperature (K)", 295.0, 305.0, step=0.1, key="air")
            st.number_input("Process temperature (K)", 305.0, 315.0, step=0.1, key="process")
        with right:
            st.number_input("Rotational speed (rpm)", 1100, 2800, step=10, key="rpm")
            st.number_input("Torque (Nm)", 10.0, 80.0, step=0.1, key="torque")
            st.number_input("Tool wear (min)", 0, 250, step=1, key="wear")
        submitted = st.form_submit_button("Analyze conditions", type="primary", use_container_width=True)
    if submitted:
        try:
            row = dict(zip(FEATURES, [st.session_state[k] for k in FIELDS]))
            data = pd.DataFrame([row], columns=FEATURES)
            score = float(model.predict_proba(prepare_features(data, engineered))[0, positive_index])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Model returned an invalid score.")
            alert = score >= threshold
            result = {"Timestamp (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"), **row,
                      "Failure score": score, "Threshold": threshold, "Alert": "Failure alert" if alert else "No alert"}
            st.session_state.last_result = result
            st.session_state.history = (st.session_state.history + [result])[-500:]
        except Exception as exc:
            st.session_state.last_result = None
            st.error(f"Prediction failed: {exc}")
    result = st.session_state.last_result
    st.divider()
    st.subheader("Latest prediction")
    if result is None:
        st.info("Submit operating conditions to view the model output.")
    else:
        st.caption(f"Last analyzed: {result['Timestamp (UTC)']} · Results refer to submitted values, not unsaved form edits.")
        a,b,c,d = st.columns(4)
        a.metric("Air temperature", f"{result[FEATURES[1]]:.1f} K")
        b.metric("Rotational speed", f"{result[FEATURES[3]]:,} rpm")
        c.metric("Torque", f"{result[FEATURES[4]]:.1f} Nm")
        d.metric("Tool wear", f"{result[FEATURES[5]]} min")
        g, report = st.columns([1, 1])
        alert = result["Alert"] == "Failure alert"
        with g:
            st.image(gauge(result["Failure score"], result["Threshold"], alert), use_container_width=True)
        with report:
            st.metric("Process temperature", f"{result[FEATURES[2]]:.1f} K")
            st.write(f"Product quality: **{result['Type']}**")
            if alert:
                st.warning("Failure alert: the score meets or exceeds the decision threshold.")
                st.write("Demonstration advisory: flag this scenario for review. No specific failure cause is established.")
            else:
                st.info("No failure alert at this threshold. This does not guarantee safe operation.")
            st.caption("The score is not a calibrated failure probability or an estimate of remaining useful life.")
        with st.expander("Submitted input data"):
            st.dataframe(pd.DataFrame([{k: result[k] for k in FEATURES}]), hide_index=True, use_container_width=True)

        st.caption("Open Explainable AI (SHAP) to inspect the contributions behind this submitted prediction.")

with explainability:
    st.subheader("Explainable AI — Local TreeSHAP")
    st.caption("Understand the latest submitted prediction, not unsaved changes to the form.")
    result = st.session_state.last_result
    if result is None:
        st.info("Analyze a scenario in the Dashboard first.")
    else:
        try:
            import altair as alt  # Included in the Streamlit dependencies.
            row = pd.DataFrame([{k: result[k] for k in FEATURES}], columns=FEATURES)
            table, baseline, margin, reconstructed_score = explain_xgboost(
                model, row, engineered, result["Failure score"])
            st.caption(f"Analyzed: {result['Timestamp (UTC)']} · {model_name}")
            a, b, c = st.columns(3)
            a.metric("Failure model score", f"{result['Failure score']:.1%}")
            b.metric("Decision threshold", f"{result['Threshold']:.1%}")
            c.metric("Decision", result["Alert"])
            st.markdown("**Feature contributions to this prediction**")
            st.caption("Red increases the failure-class score relative to the model baseline; teal decreases it. Magnitudes are in log-odds, not percentage points.")
            chart = alt.Chart(table).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("SHAP contribution:Q", title="SHAP value (log-odds)", scale=alt.Scale(zero=True)),
                y=alt.Y("Feature:N", sort=table["Feature"].tolist(), title=None, axis=alt.Axis(labelLimit=280)),
                color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises score", "Lowers score", "Neutral"], range=["#ef5350", "#2fb5a0", "#94a3b8"]), legend=alt.Legend(title=None)),
                tooltip=[alt.Tooltip("Feature:N"), alt.Tooltip("Observed value:N"), alt.Tooltip("SHAP contribution:Q", format="+.4f"), alt.Tooltip("Direction:N")]
            ).properties(height=max(260, 34 * len(table)))
            zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#94a3b8").encode(x="zero:Q")
            st.altair_chart(chart + zero, use_container_width=True)
            left, right = st.columns(2)
            for col, title, mask, ascending in [(left, "Largest score increases", table["SHAP contribution"] > 1e-8, False), (right, "Largest score decreases", table["SHAP contribution"] < -1e-8, True)]:
                with col:
                    st.write(f"**{title}**")
                    subset = table.loc[mask].sort_values("SHAP contribution", ascending=ascending).head(3)
                    if subset.empty:
                        st.caption("No nonzero contributions in this direction.")
                    for _, item in subset.iterrows():
                        st.write(f"{item['Feature']}: **{item['SHAP contribution']:+.4f}** (value: {item['Observed value']})")
            st.dataframe(table.assign(**{"SHAP contribution":table["SHAP contribution"].map(lambda x: f"{x:+.5f}")}), hide_index=True, use_container_width=True)
            st.download_button("Download SHAP explanation (CSV)", table.to_csv(index=False).encode("utf-8"), file_name="prediction_shap.csv", mime="text/csv")
            with st.expander("How the prediction is reconstructed", expanded=True):
                a,b,c = st.columns(3)
                a.metric("Baseline (log-odds)", f"{baseline:.4f}")
                b.metric("Sum of contributions", f"{table['SHAP contribution'].sum():+.4f}")
                c.metric("Final margin (log-odds)", f"{margin:.4f}")
                st.latex(r"z = \phi_0 + \sum_i \phi_i,\quad s = \frac{1}{1+e^{-z}}")
                st.write(f"Reconstructed score: **{reconstructed_score:.4%}**. Matches the model output within numerical tolerance.")
                st.caption("Baseline is the native TreeSHAP bias term, based on the fitted tree statistics; it is not the empirical failure rate.")
            st.info("SHAP explains the model, not the physical cause of a failure. Correlated and derived features can share attribution. Product-type one-hot contributions are summed into Type; this is an aggregation, not a new grouped Shapley calculation. Scores are not calibrated probabilities or operational safety advice.")
        except Exception as exc:
            st.warning(f"Local explanation unavailable: {exc}")

with performance:
    st.subheader("Global feature importance")
    st.caption("Relative importance across the trained estimator, not the cause of an individual prediction.")
    try:
        estimator = model.named_steps["model"]
        prep = model.named_steps["preprocessing"]
        names = prep.get_feature_names_out()
        values = estimator.feature_importances_
        if len(names) != len(values):
            raise ValueError("Feature importance dimensions do not match.")
        groups = dict.fromkeys(FEATURES + (DERIVED if engineered else []), 0.)
        for name, value in zip(names, values):
            name = str(name)
            prefix, original = name.split("__", 1)
            key = "Type" if prefix == "categorical" and original.startswith("Type_") else original
            if key not in groups:
                raise ValueError(f"Unrecognized transformed feature: {name}")
            groups[key] += float(value)
        importance = pd.DataFrame({"Feature": list(groups), "Importance": list(groups.values())}).sort_values("Importance", ascending=False)
        st.bar_chart(importance.set_index("Feature"), horizontal=True)
        st.dataframe(importance.assign(Importance=importance["Importance"].map(lambda x: f"{x:.2%}")), hide_index=True, use_container_width=True)
        st.caption("One-hot encoded product categories are aggregated into Type. Tree-based global importances can be biased and do not establish causality.")
    except Exception as exc:
        st.info(f"Tree-based importance is unavailable for this model: {exc}")
    st.divider()
    st.subheader("Reused test benchmark")
    st.caption("Previously consulted in V1; exploratory comparison, not new independent validation.")
    test_path = ARTIFACTS / "test_metrics.json"
    if test_path.exists():
        try:
            metrics = json.loads(test_path.read_text(encoding="utf-8"))
            if metrics.get("run_id") != run_id or metrics.get("model") != model_name or not math.isclose(float(metrics.get("threshold", -1)), threshold, abs_tol=1e-8):
                raise ValueError("Metrics do not match the model name and threshold.")
            keys = ["precision", "recall", "f1", "balanced_accuracy", "average_precision", "f2"]
            vals = [float(metrics[key]) for key in keys]
            if any(not math.isfinite(x) or not 0 <= x <= 1 for x in vals):
                raise ValueError("Invalid metric value.")
            for col, label, val in zip(st.columns(3), ["Precision", "Recall", "F1-score"], vals[:3]):
                col.metric(label, f"{val:.1%}")
            for col, label, val in zip(st.columns(3), ["Balanced accuracy", "Average precision", "F2-score"], vals[3:]):
                col.metric(label, f"{val:.1%}")
            st.caption("Source: test_metrics.json; training run ID, model and threshold checked.")
            st.write("**Confusion matrix — counts**")
            st.dataframe(pd.DataFrame([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], index=["Actual no failure", "Actual failure"], columns=["No alert", "Alert"]))
            st.caption("F2 gives more weight to recall than F1.")
        except Exception as exc:
            st.warning(f"Cannot display test metrics: {exc}")
    else:
        st.info("Optional: export test_metrics.json from the training notebook and place it inside v3_portable_artifacts to display real test metrics.")
    st.caption("Precision: fraction of alerts that are true failures. Recall: fraction of failures detected. F1: harmonic mean of precision and recall. Balanced accuracy: average of class recalls. Average precision: summary of precision-recall ranking.")
    st.subheader("Validation model comparison")
    comparison_path = ARTIFACTS / "validation_metrics.csv"
    if comparison_path.exists():
        try:
            comparison = pd.read_csv(comparison_path)
            if not comparison["run_id"].eq(run_id).all():
                raise ValueError("Comparison belongs to a different training run.")
            columns = ["model", "threshold", "precision", "recall", "f1", "f2", "balanced_accuracy", "average_precision", "meets_precision_floor"]
            st.dataframe(comparison[columns].round(4), hide_index=True, use_container_width=True)
            st.caption("Validation metrics used for model and threshold selection, not independent test results.")
        except Exception as exc:
            st.warning(f"Cannot display validation comparison: {exc}")
    else:
        st.info("Add validation_metrics.csv to v3_portable_artifacts (exported by the V2 notebook).")

with history:
    st.subheader("Prediction history")
    st.caption("Up to 500 predictions stored in this browser session. Download before closing or restarting the app.")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        a,b,c = st.columns(3)
        a.metric("Scenarios analyzed", len(df))
        b.metric("Failure alerts", int(df["Alert"].eq("Failure alert").sum()))
        c.metric("No alert", int(df["Alert"].eq("No alert").sum()))
        trend = df[["Failure score", "Threshold"]].copy()
        trend.index = range(1, len(trend)+1)
        trend.index.name = "Prediction number"
        st.line_chart(trend)
        st.caption("Sequence of submitted scenarios, not a time series from physical sensors.")
        st.dataframe(df.iloc[::-1], hide_index=True, use_container_width=True)
        st.download_button("Download history (CSV)", df.to_csv(index=False).encode("utf-8"), file_name="prediction_history.csv", mime="text/csv")
        st.button("Clear session history and latest result", on_click=clear_history)
    else:
        st.info("No predictions yet. Analyze a scenario on the Dashboard to populate this tab.")

with about:
    st.subheader("How the system works")
    st.markdown("""1. Enter product quality and five numerical operating measurements.
2. The application calculates derived features if enabled; the saved pipeline applies its fitted preprocessing.
3. The trained classifier returns a score for class 1 (machine failure).
4. A failure alert is raised when the score meets or exceeds the validation-selected threshold.
5. Native XGBoost TreeSHAP explains the latest prediction in log-odds using the same preprocessed inputs, with an additivity and score reconstruction check.

**Training methodology**: the accompanying notebook uses stratified 60/20/20 training, validation and test splits, compares Logistic Regression, Decision Tree, Random Forest and XGBoost, tunes hyperparameters with stratified cross-validation, and selects the model and threshold using validation F2 with a 50% precision target if feasible. The previously consulted V1 test is reused as an exploratory benchmark.

**Limitations**: AI4I 2020 contains synthetic observations. This system classifies operating conditions; it does not forecast when a failure will occur, establish a cause, or measure remaining useful life. Model scores are not calibrated probabilities. Input limits are illustrative, not engineering safety limits. The prototype is not validated for real equipment or maintenance decisions.""")
    st.markdown("**Stack:** Python · Pandas · scikit-learn · XGBoost · native TreeSHAP · joblib · Streamlit")

st.divider()
st.caption("Industrial AI · Educational portfolio prototype · No connection to live machinery · Not for operational or safety decisions.")
