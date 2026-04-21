from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


MODEL_CANDIDATES = ["WineQT.pkl", "wine.pkl"]
DATA_CANDIDATES = ["wine.csv"]

TARGET_COLUMN = "Wine"
MODEL_FEATURES = [
    "Alcohol",
    "Malic.acid",
    "Ash",
    "Acl",
    "Mg",
    "Phenols",
    "Flavanoids",
    "Nonflavanoid.phenols",
    "Proanth",
    "Color.int",
    "Hue",
    "OD",
    "Proline",
]

CLASS_LABELS = {
    0: 1,
    1: 2,
    2: 3,
    1: 1,
    2: 2,
    3: 3,
}


@st.cache_data
def load_reference_data():
    for file_name in DATA_CANDIDATES:
        data_path = Path(file_name)
        if data_path.exists():
            return pd.read_csv(data_path)
    raise FileNotFoundError("No reference dataset found. Add `wine.csv` to the project folder.")


@st.cache_resource
def load_model():
    expected_set = set(MODEL_FEATURES)
    for model_name in MODEL_CANDIDATES:
        model_path = Path(model_name)
        if not model_path.exists():
            continue

        model = joblib.load(model_path)
        feature_names = list(getattr(model, "feature_names_in_", []))

        if feature_names and set(feature_names) == expected_set:
            return model, str(model_path), feature_names
        if not feature_names and getattr(model, "n_features_in_", None) == len(MODEL_FEATURES):
            return model, str(model_path), MODEL_FEATURES

    raise ValueError("No matching wine class model was found. Expected a model trained on `wine.csv` features.")


def inject_styles():
    st.markdown(
        """
        <style>
        .stApp {
            background: #ffffff;
            color: #111111;
        }
        .stApp, .stApp p, .stApp label, .stApp li, .stApp span {
            color: #111111;
        }
        .stMarkdown, .stText, .stCaption, .stCode, .stAlert {
            color: #111111;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #000000;
        }
        .hero {
            padding: 1.5rem 1.7rem;
            border-radius: 22px;
            background: #ffffff;
            color: #111111;
            box-shadow: 0 12px 24px rgba(0, 0, 0, 0.12);
            margin-bottom: 1rem;
            border: 1px solid #111111;
        }
        .hero h1 {
            margin: 0;
            font-size: 2.2rem;
            color: #111111;
        }
        .hero p {
            margin: 0.45rem 0 0 0;
            color: #111111;
            font-size: 1rem;
        }
        .panel {
            background: #ffffff;
            border: 1px solid #d9d9d9;
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
        }
        .risk-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            color: #111111;
            background: #ffffff;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
            border: 1px solid #111111;
        }
        .risk-card h3, .risk-card h2, .risk-card p {
            margin: 0;
            color: #111111;
        }
        .risk-card p {
            margin-top: 0.35rem;
            color: #111111;
        }
        .stButton > button, .stFormSubmitButton > button {
            width: 100%;
            border-radius: 14px;
            border: 1px solid #111111;
            padding: 0.8rem 1rem;
            font-weight: 700;
            background: #ffffff;
            color: #111111;
            box-shadow: none;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            background: #f3f3f3;
            color: #111111;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #d9d9d9;
            padding: 0.9rem;
            border-radius: 16px;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div {
            color: #111111;
        }
        div[data-baseweb="input"] input,
        div[data-baseweb="input"] textarea,
        div[data-baseweb="select"] input {
            color: #111111 !important;
            -webkit-text-fill-color: #111111 !important;
            background: #ffffff !important;
        }
        div[data-baseweb="input"] {
            background: #ffffff;
            border: 1px solid #bfbfbf;
            border-radius: 10px;
        }
        [data-testid="stDataFrame"] * {
            color: #111111 !important;
        }
        [data-testid="stExpander"] * {
            color: #111111;
        }
        [data-testid="stCodeBlock"] pre,
        .stCodeBlock pre,
        code {
            color: #111111 !important;
            background: #f5f5f5 !important;
        }
        [data-testid="stNumberInput"] label,
        [data-testid="stTextInput"] label,
        [data-testid="stSelectbox"] label {
            color: #111111 !important;
            font-weight: 600;
        }
        [data-testid="stDataFrame"] {
            background: #ffffff;
        }
        .stAlert {
            background: #ffffff !important;
            color: #111111 !important;
            border: 1px solid #d9d9d9 !important;
        }
        .stProgress > div > div {
            background-color: #111111 !important;
        }
        .stProgress > div {
            background-color: #e9e9e9 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_default_values(df):
    means = df[MODEL_FEATURES].mean(numeric_only=True)
    return {column: float(means.get(column, 0.0)) for column in MODEL_FEATURES}


def decode_class_label(prediction):
    try:
        return CLASS_LABELS[int(prediction)]
    except (ValueError, KeyError, TypeError):
        return prediction


def build_input_frame(feature_names, default_values):
    values = {}

    with st.form("wine_class_prediction_form"):
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Wine Chemistry Inputs")
        st.caption("Update the feature values and run the model to classify the wine sample.")

        cols = st.columns(2)
        for idx, feature in enumerate(feature_names):
            with cols[idx % 2]:
                values[feature] = st.number_input(
                    feature,
                    value=float(default_values.get(feature, 0.0)),
                    format="%.6f",
                )

        action_cols = st.columns([1.4, 1])
        with action_cols[0]:
            submitted = st.form_submit_button("Predict Wine Class")
        with action_cols[1]:
            st.caption("Tip: defaults come from the average values in `wine.csv`.")

        st.markdown("</div>", unsafe_allow_html=True)

    if not submitted:
        return None

    return pd.DataFrame([values], columns=feature_names)


def compute_risk_details(probabilities):
    top_probability = float(np.max(probabilities))
    risk_score = round((1 - top_probability) * 100, 1)

    if risk_score <= 20:
        risk_level = "Low"
        risk_note = "The model is strongly aligned with one wine class."
    elif risk_score <= 40:
        risk_level = "Moderate"
        risk_note = "The prediction is reasonable, but another class remains competitive."
    else:
        risk_level = "High"
        risk_note = "The sample sits near class boundaries, so treat this result cautiously."

    return risk_score, risk_level, top_probability, risk_note


def build_probability_frame(model, input_df):
    probabilities = model.predict_proba(input_df)[0]
    class_labels = getattr(model, "classes_", range(len(probabilities)))
    decoded_labels = [decode_class_label(label) for label in class_labels]
    prob_df = pd.DataFrame(
        {
            "wine_class": decoded_labels,
            "encoded_class": class_labels,
            "probability": probabilities,
        }
    ).sort_values("wine_class")
    return prob_df, probabilities


def build_feature_comparison(input_df, default_values):
    rows = []
    for column in input_df.columns:
        baseline = float(default_values.get(column, 0.0))
        current_value = float(input_df.iloc[0][column])
        delta = current_value - baseline
        pct_delta = 0.0 if baseline == 0 else (delta / baseline) * 100
        rows.append(
            {
                "feature": column,
                "input_value": current_value,
                "baseline_value": baseline,
                "difference": delta,
                "pct_difference": pct_delta,
            }
        )
    return pd.DataFrame(rows)


def render_prediction_dashboard(predicted_class, encoded_prediction, risk_score, risk_level, top_probability, risk_note):
    class_col, confidence_col, risk_col = st.columns([1, 1, 1.15])

    with class_col:
        st.metric("Predicted Wine Class", predicted_class)
    with confidence_col:
        st.metric("Model Confidence", f"{top_probability * 100:.1f}%")
    with risk_col:
        st.markdown(
            f"""
            <div class="risk-card">
                <h3>Prediction Risk</h3>
                <h2>{risk_score}% • {risk_level}</h2>
                <p>{risk_note}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(f"Encoded model output: {encoded_prediction}")
    st.progress(min(int(round(top_probability * 100)), 100), text=f"Confidence gauge: {top_probability * 100:.1f}%")


def build_top_feature_cards(feature_df):
    ranked = feature_df.reindex(feature_df["pct_difference"].abs().sort_values(ascending=False).index)
    return ranked.head(3)


def build_class_profile_summary(class_profile_df, predicted_class, input_df):
    profile_row = class_profile_df[class_profile_df["wine_class"] == predicted_class]
    if profile_row.empty:
        return pd.DataFrame()

    profile_row = profile_row.iloc[0]
    rows = []
    for feature in MODEL_FEATURES:
        class_avg = float(profile_row[feature])
        input_value = float(input_df.iloc[0][feature])
        gap = input_value - class_avg
        rows.append(
            {
                "feature": feature,
                "input_value": round(input_value, 3),
                "class_average": round(class_avg, 3),
                "gap_vs_class": round(gap, 3),
            }
        )
    summary = pd.DataFrame(rows)
    summary["abs_gap"] = summary["gap_vs_class"].abs()
    return summary.sort_values("abs_gap").drop(columns=["abs_gap"])


def render_dashboard_sections(prob_df, feature_df, class_profile_df, predicted_class, input_df):
    ranked_probs = prob_df.sort_values("probability", ascending=False).copy()
    ranked_probs["probability"] = (ranked_probs["probability"] * 100).round(1).astype(str) + "%"

    top_features = build_top_feature_cards(feature_df)
    top_features["pct_difference"] = top_features["pct_difference"].round(1)
    top_features["difference"] = top_features["difference"].round(3)

    closest_profile = build_class_profile_summary(class_profile_df, predicted_class, input_df).head(5)
    farthest_profile = build_class_profile_summary(class_profile_df, predicted_class, input_df).sort_values(
        "gap_vs_class", key=lambda s: s.abs(), ascending=False
    ).head(5)

    top_col, mid_col, side_col = st.columns([1.1, 1.1, 0.95])

    with top_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Class Ranking")
        st.dataframe(
            ranked_probs[["wine_class", "probability", "encoded_class"]],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("This ranks the most likely classes for the current sample.")
        st.markdown("</div>", unsafe_allow_html=True)

    with mid_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Top Feature Deviations")
        for row in top_features.itertuples(index=False):
            direction = "above" if row.difference > 0 else "below"
            st.metric(row.feature, f"{row.input_value:.3f}", f"{row.pct_difference:.1f}% {direction} baseline")
        st.markdown("</div>", unsafe_allow_html=True)

    with side_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Sample Snapshot")
        st.metric("Alcohol", f"{float(input_df.iloc[0]['Alcohol']):.2f}")
        st.metric("Phenols", f"{float(input_df.iloc[0]['Phenols']):.2f}")
        st.metric("Proline", f"{float(input_df.iloc[0]['Proline']):.0f}")
        st.caption("Quick-glance chemistry values for the submitted sample.")
        st.markdown("</div>", unsafe_allow_html=True)

    detail_col, fit_col = st.columns([1, 1])

    with detail_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Closest Match to Predicted Class")
        st.dataframe(closest_profile, use_container_width=True, hide_index=True)
        st.caption("These features are most aligned with the average profile of the predicted class.")
        st.markdown("</div>", unsafe_allow_html=True)

    with fit_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Largest Gaps vs Predicted Class")
        st.dataframe(farthest_profile, use_container_width=True, hide_index=True)
        st.caption("These are the main chemistry values pulling the sample away from a typical class profile.")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Detailed Feature Table"):
        display_df = feature_df.copy()
        display_df["difference"] = display_df["difference"].round(4)
        display_df["pct_difference"] = display_df["pct_difference"].round(2)
        st.dataframe(display_df, use_container_width=True, hide_index=True)


def build_class_profiles(df):
    class_means = df.groupby(TARGET_COLUMN)[MODEL_FEATURES].mean(numeric_only=True).reset_index()
    class_means = class_means.rename(columns={TARGET_COLUMN: "wine_class"})
    return class_means


def main():
    st.set_page_config(page_title="Wine Class Predictor", layout="wide")
    inject_styles()

    st.markdown(
        """
        <div class="hero">
            <h1>Wine Class Intelligence Dashboard</h1>
            <p>Classify a wine sample, inspect model confidence, and compare chemistry inputs against the dataset profile.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        reference_df = load_reference_data()
        default_values = get_default_values(reference_df)
        class_profile_df = build_class_profiles(reference_df)
    except Exception as exc:
        st.error(str(exc))
        return

    st.write("Expected input features:")
    st.code(", ".join(MODEL_FEATURES))

    try:
        model, model_path, feature_names = load_model()
        st.success(f"Loaded model: `{model_path}`")
    except Exception as exc:
        st.error(str(exc))
        return

    input_df = build_input_frame(feature_names, default_values)
    if input_df is None:
        st.info("Enter the chemistry values and click Predict Wine Class.")
        return

    try:
        encoded_prediction = model.predict(input_df)[0]
        predicted_class = decode_class_label(encoded_prediction)

        if hasattr(model, "predict_proba"):
            prob_df, probabilities = build_probability_frame(model, input_df)
            risk_score, risk_level, top_probability, risk_note = compute_risk_details(probabilities)
        else:
            prob_df = None
            risk_score, risk_level, top_probability, risk_note = 50.0, "Moderate", 0.5, "Risk score is approximate because the model does not expose probabilities."

        render_prediction_dashboard(
            predicted_class,
            encoded_prediction,
            risk_score,
            risk_level,
            top_probability,
            risk_note,
        )

        feature_df = build_feature_comparison(input_df, default_values)
        if prob_df is not None:
            render_dashboard_sections(prob_df, feature_df, class_profile_df, predicted_class, input_df)
        else:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.subheader("Feature Shift Table")
            st.dataframe(feature_df, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
