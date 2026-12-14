from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data import load_dataset, validate_dataset, prepare_dataframe
from src.modeling import TARGET, train_models, save_artifacts, build_features

st.set_page_config(page_title="Highway Accident Intelligence", page_icon="🚦", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1500px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(115deg,#102a43,#176b87); color: white; margin-bottom: 1rem;}
.hero h1 {color:white; margin:0; font-size:2rem;}
.hero p {color:#d7e8f2; margin:.45rem 0 0;}
.small-note {color:#64748b; font-size:.85rem;}
</style>
<div class="hero">
<h1>🚦 Indian Highway Accident Intelligence</h1>
<p>Explore highway accident patterns, train severity-classification models and inspect model outputs.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def read_source():
    return load_dataset()

def get_data():
    uploaded = st.sidebar.file_uploader("Upload the Zenodo CSV", type=["csv"])
    if uploaded is not None:
        return pd.read_csv(uploaded), "Uploaded CSV"
    try:
        return read_source(), "Zenodo dataset"
    except Exception as exc:
        st.error(f"Could not download the dataset automatically: {exc}")
        st.info("Download ETP_4_New_Data_Accidents.csv from the Zenodo source and upload it in the sidebar.")
        st.stop()

with st.sidebar:
    st.title("Control panel")
    st.caption("Dataset: Zenodo 16946653")
    st.markdown("[Open original dataset ↗](https://zenodo.org/records/16946653)")
    st.divider()
    st.caption("Models are trained locally when you click Train models.")

df, source_name = get_data()
valid, errors = validate_dataset(df)
if not valid:
    st.error("Dataset validation failed")
    for error in errors:
        st.write(f"- {error}")
    st.stop()

prepared = prepare_dataframe(df)
st.caption(f"Data source: {source_name} · {len(df):,} rows · {len(df.columns)} source columns")
if "Accident_Location_A" in df:
    location_options = ["All"] + sorted(df["Accident_Location_A"].dropna().astype(str).unique().tolist())
    chosen_location = st.selectbox("Filter highway/location code", location_options)
    if chosen_location != "All":
        view = df[df["Accident_Location_A"].astype(str) == chosen_location].copy()
    else:
        view = df.copy()
else:
    view = df.copy()

c1,c2,c3,c4 = st.columns(4)
c1.metric("Accident records", f"{len(view):,}")
c2.metric("Severity classes", str(view[TARGET].nunique()))
c3.metric("Highway/location codes", str(view["Accident_Location_A"].nunique()) if "Accident_Location_A" in view else "—")
c4.metric("Missing cells", f"{int(view.isna().sum().sum()):,}")

tab1,tab2,tab3,tab4 = st.tabs(["Overview", "Patterns", "Train & evaluate", "Predict"])

with tab1:
    left,right = st.columns([1.15,1])
    with left:
        st.subheader("Severity class distribution")
        counts = view[TARGET].astype(str).value_counts().sort_index().rename_axis("Source severity class").reset_index(name="Accidents")
        st.plotly_chart(px.bar(counts, x="Source severity class", y="Accidents", color="Source severity class",
                               title="Recorded accidents by source class"), use_container_width=True)
    with right:
        st.subheader("Dataset quality")
        quality = pd.DataFrame({"column":view.columns,"missing":view.isna().sum().values,
                                "missing_%":(view.isna().mean().values*100).round(2)})
        st.dataframe(quality, use_container_width=True, hide_index=True)
    st.subheader("Sample records")
    st.dataframe(view.head(30), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Accident patterns in the recorded dataset")
    p1,p2 = st.columns(2)
    with p1:
        if "Accident_Hour" in prepared:
            hourly = prepared.groupby("Accident_Hour", dropna=True).size().reset_index(name="Records")
            st.plotly_chart(px.line(hourly, x="Accident_Hour", y="Records", markers=True,
                                    title="Recorded accidents by hour"), use_container_width=True)
        if "Accident_Location_A" in view:
            loc = view["Accident_Location_A"].astype(str).value_counts().rename_axis("Location code").reset_index(name="Records")
            st.plotly_chart(px.bar(loc, x="Location code", y="Records", title="Records by location code"), use_container_width=True)
    with p2:
        if "Day_of_Week" in view:
            day = view["Day_of_Week"].astype(str).value_counts().rename_axis("Day code").reset_index(name="Records")
            st.plotly_chart(px.bar(day, x="Day code", y="Records", title="Records by weekday code"), use_container_width=True)
        if "Road_Condition_F" in view:
            cond = view.groupby(["Road_Condition_F", TARGET], dropna=False).size().reset_index(name="Records")
            cond["Road condition code"] = cond["Road_Condition_F"].astype(str)
            cond["Severity class"] = cond[TARGET].astype(str)
            st.plotly_chart(px.bar(cond, x="Road condition code", y="Records", color="Severity class",
                                   barmode="group", title="Severity classes by road-condition code"), use_container_width=True)
    st.caption("Codes are displayed as source codes. Their semantic meanings are intentionally not guessed.")

with tab3:
    st.subheader("Train and compare classification models")
    st.write("The target is Accident_Severity_C. The app uses a stratified holdout set and emphasizes macro-F1 and balanced accuracy.")
    test_size = st.slider("Test set fraction", min_value=0.15, max_value=0.35, value=0.20, step=0.05)
    if st.button("Train models", type="primary"):
        with st.spinner("Training baseline, Logistic Regression and Random Forest..."):
            try:
                model, evaluation, X_test, y_test = train_models(df, test_size=test_size)
                save_artifacts(model, evaluation)
                st.session_state["trained"] = True
                st.session_state["evaluation"] = evaluation
                st.success(f"Training complete. Best model by macro-F1: {evaluation['best_model']}")
            except Exception as exc:
                st.exception(exc)
    evaluation = st.session_state.get("evaluation")
    if evaluation:
        metrics = pd.DataFrame(evaluation["metrics"]).set_index("model")
        st.dataframe(metrics.style.format("{:.3f}"), use_container_width=True)
        best = evaluation["best_model"]
        st.subheader(f"Best model: {best}")
        labels = evaluation["labels"]
        matrix = pd.DataFrame(evaluation["confusion_matrix"], index=labels, columns=labels)
        st.plotly_chart(px.imshow(matrix, text_auto=True, aspect="auto",
                                  labels=dict(x="Predicted class", y="Actual class", color="Count"),
                                  title="Confusion matrix"), use_container_width=True)
        report = pd.DataFrame(evaluation["classification_report"]).T
        st.dataframe(report.round(3), use_container_width=True)
        st.download_button("Download evaluation JSON", json.dumps(evaluation, indent=2),
                           file_name="evaluation.json", mime="application/json")
    else:
        st.info("Click Train models to generate evaluation metrics and save the inference model.")

with tab4:
    st.subheader("Estimate a recorded-severity class")
    model_path = Path("artifacts/severity_model.joblib")
    if not model_path.exists():
        st.info("Train a model in the previous tab first.")
    else:
        import joblib
        model = joblib.load(model_path)
        feature_columns = list(model.feature_names_in_)
        source = df.dropna(subset=[TARGET])
        form_values = {}
        with st.form("prediction_form"):
            cols = st.columns(2)
            for idx, column in enumerate(feature_columns):
                options = sorted(source[column].dropna().astype(str).unique().tolist()) if column in source else []
                with cols[idx % 2]:
                    if column == "Accident_Location_A_Chainage_km":
                        form_values[column] = st.number_input(column, value=float(pd.to_numeric(source[column], errors="coerce").median()))
                    elif options and len(options) <= 40:
                        chosen = st.selectbox(column, options)
                        form_values[column] = chosen
                    else:
                        form_values[column] = st.text_input(column, value=options[0] if options else "")
            submitted = st.form_submit_button("Estimate severity class", type="primary")
        if submitted:
            row = pd.DataFrame([form_values]).reindex(columns=feature_columns)
            prediction = str(model.predict(row)[0])
            st.metric("Estimated source severity class", prediction)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(row)[0]
                prob_df = pd.DataFrame({"Source class":model.classes_.astype(str), "Model probability":probs})
                st.plotly_chart(px.bar(prob_df, x="Source class", y="Model probability",
                                       title="Model class probabilities"), use_container_width=True)
            st.warning("This is retrospective classification from recorded accident attributes, not a pre-crash warning or a validated operational safety prediction.")

st.divider()
st.markdown("**Data source:** [Zenodo 16946653](https://zenodo.org/records/16946653) · CC BY 4.0. Dataset creators must be credited when reusing the data.")
st.caption("Educational research prototype. Not for emergency dispatch, road closure, or other operational safety decisions.")
