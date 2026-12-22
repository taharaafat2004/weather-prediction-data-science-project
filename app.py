"""Streamlit application.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from predict import (known_categories, load_models, predict, read_history,  # noqa: E402
                     save_predictions, validate)
from prepare import (FEATURES, INPUT_COLUMNS, NUMERIC_COLUMNS, VALID_RANGES,  # noqa: E402
                     add_features)

RESULTS = ROOT / "results"

st.set_page_config(page_title="Tomorrow's Weather", layout="wide")


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def read(name):
    return pd.read_csv(RESULTS / name)


if not (ROOT / "models" / "classification.joblib").exists():
    st.error("Models were not found. Run first:  python src/train.py")
    st.stop()

regression, classification, clustering = get_models()
test = read("test_data.csv")
categories = known_categories(classification["models"][classification["best"]])


def choose_models():
    """Let the user select a trained model for each task."""
    left, right = st.columns(2)
    reg_names = list(regression["models"])
    clf_names = list(classification["models"])
    reg_name = left.selectbox("Regression model", reg_names, index=reg_names.index(regression["best"]))
    clf_name = right.selectbox("Classification model", clf_names,
                               index=clf_names.index(classification["best"]))
    return regression["models"][reg_name], classification["models"][clf_name]


def show_messages(errors, warnings):
    for message in errors:
        st.error(message)
    for message in warnings:
        st.warning(message)


page = st.sidebar.radio("Pages", ["Overview", "Data exploration", "Single prediction",
                                  "Batch prediction (CSV)", "Clusters", "Model comparison",
                                  "Decision threshold", "Prediction history"])

# ---------------------------------------------------------------------------
if page == "Overview":
    st.title("Tomorrow's Weather Prediction System")
    st.write("Using today's weather measurements from Australian weather stations, the system predicts:")
    st.markdown("""
- **Regression:** tomorrow's maximum temperature (°C)
- **Classification:** will it rain tomorrow? (with probability)
- **Clustering:** what type of weather day is today?

**Users:** farmers, event organizers, delivery companies and anyone planning outdoor work.

**Prediction time:** end of today (after the 3 pm readings).
""")
    st.info(f"Best regression model: **{regression['best']}**  |  "
            f"Best classification model: **{classification['best']}**  |  Test rows: **{len(test)}**")

elif page == "Data exploration":
    st.title("Data exploration (test period)")
    location = st.selectbox("Location", ["All"] + sorted(test["Location"].unique()))
    data = test if location == "All" else test[test["Location"] == location]
    st.dataframe(data[NUMERIC_COLUMNS].describe().round(2))

    column = st.selectbox("Variable", NUMERIC_COLUMNS, index=1)
    left, right = st.columns(2)
    left.plotly_chart(px.histogram(data, x=column, color="RainTomorrow",
                                   title=f"Distribution of {column}"))
    right.plotly_chart(px.box(data, x="RainTomorrow", y=column,
                              title=f"{column} before rainy and dry days"))

    monthly = data.groupby("Month")[["MaxTemp", "MinTemp"]].mean().reset_index()
    left.plotly_chart(px.line(monthly, x="Month", y=["MaxTemp", "MinTemp"],
                              labels={"value": "Temperature (°C)"}, title="Temperature by month"))
    share = data["RainTomorrow"].value_counts().reset_index()
    right.plotly_chart(px.pie(share, names="RainTomorrow", values="count",
                              title="Share of days followed by rain"))

elif page == "Single prediction":
    st.title("Predict from manual entry")
    reg_model, clf_model = choose_models()
    threshold = st.slider("Rain decision threshold", 0.05, 0.95, 0.50, 0.05)

    with st.form("input"):
        date = st.date_input("Date", value=pd.Timestamp("2026-06-15"))
        columns = st.columns(4)
        record = {"Date": str(date)}
        for i, col in enumerate(["Location", "WindGustDir", "WindDir9am", "WindDir3pm"]):
            record[col] = columns[i].selectbox(col, categories[col])
        record["RainToday"] = st.selectbox("Did it rain today?", ["No", "Yes"])
        columns = st.columns(4)
        for i, col in enumerate(NUMERIC_COLUMNS):
            typical = float(round(test[col].median(), 1))
            low, high = VALID_RANGES[col]
            record[col] = columns[i % 4].number_input(f"{col}  [{low} to {high}]", value=typical)
        submitted = st.form_submit_button("Predict")

    if submitted:
        valid, errors, warnings = validate(pd.DataFrame([record]), categories)
        show_messages(errors, warnings)
        if len(valid):
            result = predict(valid, reg_model, clf_model, clustering, threshold)
            save_predictions(result, "manual")
            row = result.iloc[0]
            a, b, c, d = st.columns(4)
            a.metric("Rain tomorrow?", row["RainTomorrow"])
            b.metric("Rain probability", f"{row['RainProbability']:.0%}")
            c.metric("Max temperature tomorrow", f"{row['MaxTempTomorrow']:.1f} °C")
            d.metric("Weather day type", f"Cluster {row['Cluster']}")

elif page == "Batch prediction (CSV)":
    st.title("Batch prediction")
    st.write("Upload a CSV file with these columns (any order):")
    st.code(",".join(INPUT_COLUMNS))
    st.download_button("Download an example file",
                       (ROOT / "samples" / "sample_valid.csv").read_bytes(), "sample_valid.csv")
    reg_model, clf_model = choose_models()
    threshold = st.slider("Rain decision threshold", 0.05, 0.95, 0.50, 0.05)
    file = st.file_uploader("CSV file", type=["csv"])
    if file is not None:
        try:
            data = pd.read_csv(file)
        except Exception as problem:
            st.error(f"This file cannot be read as CSV: {problem}")
            st.stop()
        valid, errors, warnings = validate(data, categories)
        show_messages(errors, warnings)
        if len(valid) < len(data):
            st.info(f"{len(data) - len(valid)} row(s) rejected, {len(valid)} row(s) predicted.")
        if len(valid):
            result = predict(valid, reg_model, clf_model, clustering, threshold)
            st.dataframe(result)
            st.download_button("Export results (CSV)", result.to_csv(index=False), "predictions.csv")
            if st.button("Save results to database"):
                save_predictions(result, file.name)
                st.success("Saved.")

elif page == "Clusters":
    st.title("Weather day types (K-Means++)")
    profiles = read("cluster_profiles.csv")
    st.dataframe(profiles.round(1), hide_index=True)

    sample = test.sample(min(2000, len(test)), random_state=42)
    scaled = clustering["prep"].transform(sample[clustering["features"]])
    points = clustering["pca"].transform(scaled)
    plot = pd.DataFrame({"PC1": points[:, 0], "PC2": points[:, 1],
                         "Cluster": clustering["kmeans"].predict(scaled).astype(str)})
    st.plotly_chart(px.scatter(plot, x="PC1", y="PC2", color="Cluster",
                               title="Clusters shown in 2D using PCA"))
    st.caption("Clustering of a new record is available in the two prediction pages. "
               "Hierarchical clustering cannot assign new records, so only K-Means is used here.")

elif page == "Model comparison":
    st.title("Model comparison")
    st.subheader("Regression (test set)")
    table = read("regression_results.csv")
    st.dataframe(table.round(3), hide_index=True)
    st.plotly_chart(px.bar(table, x="Model", y="RMSE", title="RMSE in °C (lower is better)"))
    st.subheader("Classification (test set)")
    table = read("classification_results.csv")
    st.dataframe(table.round(3), hide_index=True)
    st.plotly_chart(px.bar(table, x="Model", y=["F1", "ROC_AUC"], barmode="group",
                           title="F1 and ROC-AUC (higher is better)"))
    st.subheader("Experiments (5-fold validation scores)")
    st.dataframe(read("experiments.csv").round(4), hide_index=True)
    st.subheader("Clustering: K-Means++ vs Hierarchical")
    st.dataframe(read("clustering_compare.csv").round(3), hide_index=True)

elif page == "Decision threshold":
    st.title("Dynamic decision threshold")
    reg_model, clf_model = choose_models()
    threshold = st.slider("Threshold", 0.05, 0.95, 0.50, 0.05)
    data = add_features(test)
    probability = clf_model.predict_proba(data[FEATURES])[:, 1]
    actual = (test["RainTomorrow"] == "Yes").astype(int)
    predicted = (probability >= threshold).astype(int)

    a, b, c = st.columns(3)
    a.metric("Precision", f"{precision_score(actual, predicted, zero_division=0):.3f}")
    b.metric("Recall", f"{recall_score(actual, predicted):.3f}")
    c.metric("F1", f"{f1_score(actual, predicted):.3f}")
    matrix = confusion_matrix(actual, predicted)
    st.plotly_chart(px.imshow(matrix, text_auto=True, x=["No rain", "Rain"], y=["No rain", "Rain"],
                              labels={"x": "Predicted", "y": "Actual"}, title="Confusion matrix"))

    rows = []
    for value in np.arange(0.05, 0.96, 0.05):
        guess = (probability >= value).astype(int)
        rows.append({"Threshold": value, "Precision": precision_score(actual, guess, zero_division=0),
                     "Recall": recall_score(actual, guess)})
    st.plotly_chart(px.line(pd.DataFrame(rows), x="Threshold", y=["Precision", "Recall"],
                            title="Precision and recall for every threshold"))

elif page == "Prediction history":
    st.title("Prediction history (SQLite database)")
    history = read_history()
    if history.empty:
        st.info("No saved predictions yet.")
    else:
        st.dataframe(history, hide_index=True)
        a, b = st.columns(2)
        a.metric("Saved predictions", len(history))
        b.metric("Average rain probability", f"{history['RainProbability'].mean():.0%}")
