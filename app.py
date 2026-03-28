"""
Streamlit web app: predict diabetes (binary) from user-entered health metrics.

Run after training: first execute `python model.py`, then `streamlit run app.py`.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from model import ZERO_AS_MISSING_COLS

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ROOT_DIR / "figures"


def preprocess_input_row(
    row: pd.DataFrame, train_medians: pd.Series
) -> pd.DataFrame:
    """
    Match training: zeros in selected columns mean 'missing', then fill with
    training medians (same as model.py).
    """
    row = row.copy()
    for col in ZERO_AS_MISSING_COLS:
        if col in row.columns:
            row[col] = row[col].replace(0, np.nan)
    return row.fillna(train_medians)


@st.cache_resource
def load_artifacts():
    """Load scaler and trained models (cached so Streamlit does not reload every interaction)."""
    scaler_path = ARTIFACTS_DIR / "scaler.joblib"
    lr_path = ARTIFACTS_DIR / "logistic_regression.joblib"
    dt_path = ARTIFACTS_DIR / "decision_tree.joblib"
    cols_path = ARTIFACTS_DIR / "feature_columns.joblib"
    med_path = ARTIFACTS_DIR / "train_medians.joblib"

    for p in (scaler_path, lr_path, dt_path, cols_path, med_path):
        if not p.exists():
            return None

    scaler = joblib.load(scaler_path)
    lr = joblib.load(lr_path)
    dt = joblib.load(dt_path)
    feature_cols = joblib.load(cols_path)
    train_medians = joblib.load(med_path)
    return scaler, lr, dt, feature_cols, train_medians


def show_figure(path: Path, caption: str):
    """Display a saved PNG figure if it exists."""
    if path.exists():
        img = mpimg.imread(str(path))
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(img)
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(caption)
    else:
        st.warning(f"Figure not found: `{path.name}`. Run `python model.py` to generate it.")


def main():
    st.set_page_config(
        page_title="Diabetes Prediction",
        page_icon="🩺",
        layout="wide",
    )

    st.title("🩺 Diabetes Disease Prediction System")
    st.markdown(
        "Enter patient metrics to get a prediction. Uses **Logistic Regression** and "
        "**Decision Tree** models trained on the Pima Indians Diabetes dataset."
    )

    loaded = load_artifacts()
    if loaded is None:
        st.error(
            "Model files not found. Open a terminal in the project folder and run:\n\n"
            "`python model.py`\n\n"
            "Then refresh this page."
        )
        return

    scaler, lr_model, dt_model, feature_cols, train_medians = loaded

    # --- Tabs ---
    tab_predict, tab_charts, tab_about = st.tabs([
        "🔍 Predict", "📊 Charts & Analysis", "ℹ️ About"
    ])

    # =========================================================
    # TAB 1: PREDICTION
    # =========================================================
    with tab_predict:
        st.subheader("Patient Input")

        defaults = {
            "Pregnancies": 1,
            "Glucose": 120,
            "BloodPressure": 70,
            "SkinThickness": 20,
            "Insulin": 80,
            "BMI": 25.0,
            "DiabetesPedigreeFunction": 0.5,
            "Age": 35,
        }

        col1, col2 = st.columns(2)
        values = {}

        with col1:
            values["Pregnancies"] = st.number_input(
                "Pregnancies", min_value=0, max_value=20, value=defaults["Pregnancies"],
                help="Number of pregnancies (if applicable).",
            )
            values["Glucose"] = st.number_input(
                "Glucose (mg/dL)", min_value=0, max_value=300, value=defaults["Glucose"],
            )
            values["BloodPressure"] = st.number_input(
                "Blood Pressure (mm Hg)", min_value=0, max_value=200, value=defaults["BloodPressure"],
            )
            values["SkinThickness"] = st.number_input(
                "Skin Thickness (mm)", min_value=0, max_value=100, value=defaults["SkinThickness"],
            )

        with col2:
            values["Insulin"] = st.number_input(
                "Insulin (mu U/mL)", min_value=0, max_value=900, value=defaults["Insulin"],
            )
            values["BMI"] = st.number_input(
                "BMI (kg/m²)", min_value=0.0, max_value=70.0, value=defaults["BMI"], step=0.1,
            )
            values["DiabetesPedigreeFunction"] = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                max_value=3.0,
                value=defaults["DiabetesPedigreeFunction"],
                step=0.01,
                help="Family history score (higher = more genetic risk).",
            )
            values["Age"] = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=defaults["Age"]
            )

        # Input validation
        if values["Glucose"] == 0 or values["BMI"] == 0.0:
            st.warning("⚠️ Glucose and BMI cannot be 0. Please enter valid values before predicting.")

        # Build and preprocess input
        row = pd.DataFrame([[values[c] for c in feature_cols]], columns=feature_cols)
        row = preprocess_input_row(row, train_medians)
        X_scaled = scaler.transform(row)

        if st.button("🔮 Predict", type="primary"):
            st.subheader("Results")

            lr_proba = lr_model.predict_proba(X_scaled)[0]
            lr_label = int(lr_model.predict(X_scaled)[0])

            dt_proba = dt_model.predict_proba(X_scaled)[0]
            dt_label = int(dt_model.predict(X_scaled)[0])

            prob_diabetic_lr = float(lr_proba[1])
            prob_diabetic_dt = float(dt_proba[1])

            res_col1, res_col2 = st.columns(2)

            with res_col1:
                st.markdown("### 📈 Logistic Regression")
                if lr_label == 1:
                    st.error("🔴 Diabetic")
                else:
                    st.success("🟢 Not Diabetic")

                # Risk level
                if prob_diabetic_lr >= 0.7:
                    risk = "🔴 High Risk"
                elif prob_diabetic_lr >= 0.4:
                    risk = "🟡 Medium Risk"
                else:
                    risk = "🟢 Low Risk"

                st.metric("Risk Level", risk)
                st.progress(min(max(prob_diabetic_lr, 0.0), 1.0))
                st.caption(
                    f"P(diabetic) = **{prob_diabetic_lr:.2%}** · P(not diabetic) = **{1 - prob_diabetic_lr:.2%}**"
                )

            with res_col2:
                st.markdown("### 🌳 Decision Tree")
                if dt_label == 1:
                    st.error("🔴 Diabetic")
                else:
                    st.success("🟢 Not Diabetic")

                # Risk level
                if prob_diabetic_dt >= 0.7:
                    risk_dt = "🔴 High Risk"
                elif prob_diabetic_dt >= 0.4:
                    risk_dt = "🟡 Medium Risk"
                else:
                    risk_dt = "🟢 Low Risk"

                st.metric("Risk Level", risk_dt)
                st.progress(min(max(prob_diabetic_dt, 0.0), 1.0))
                st.caption(
                    f"P(diabetic) = **{prob_diabetic_dt:.2%}** · P(not diabetic) = **{1 - prob_diabetic_dt:.2%}**"
                )

            st.info(
                "**Note:** This tool is for learning only. It is **not** a medical diagnosis. "
                "Always consult qualified healthcare professionals."
            )

    # =========================================================
    # TAB 2: CHARTS & ANALYSIS
    # =========================================================
    with tab_charts:
        st.subheader("📊 Dataset Analysis & Model Visualizations")
        st.markdown("These charts are generated by running `python model.py` and saved in the `figures/` folder.")

        st.divider()

        # --- Correlation Heatmap ---
        st.markdown("### 🔥 Correlation Heatmap")
        st.markdown(
            "Shows how strongly each feature is related to diabetes outcome. "
            "**Glucose** and **BMI** have the strongest positive correlation with diabetes."
        )
        show_figure(
            FIGURES_DIR / "correlation_heatmap.png",
            "Darker red = stronger positive correlation. Diagonal is always 1.0 (feature with itself)."
        )

        st.divider()

        # --- Feature Distributions ---
        st.markdown("### 📉 Feature Distributions")
        st.markdown(
            "Histograms showing how each medical measurement is distributed across all 768 patients."
        )
        show_figure(
            FIGURES_DIR / "feature_distributions.png",
            "Notice: Insulin has a large spike near 0 — these are missing/invalid values replaced by median."
        )

        st.divider()

        # --- Outcome Comparison ---
        st.markdown("### 🆚 Diabetic vs Non-Diabetic Comparison")
        st.markdown(
            "Boxplots comparing key features between diabetic and non-diabetic patients. "
            "Diabetic patients clearly show **higher Glucose and Age** on average."
        )
        show_figure(
            FIGURES_DIR / "outcome_comparison.png",
            "The orange line inside each box = median value. Circles = outliers."
        )

        st.divider()

        # --- Model Comparison ---
        st.markdown("### 🏆 Model Performance Comparison")
        st.markdown(
            "Bar chart comparing **Accuracy**, **Precision**, and **Recall** for both models."
        )
        show_figure(
            FIGURES_DIR / "model_comparison.png",
            "Decision Tree scores higher on Recall — important for medical screening (missing a diabetic patient is costly)."
        )

        st.divider()

        # --- Feature Importance ---
        st.markdown("### ⭐ Feature Importance")
        st.markdown(
            "Which features matter most? Both models agree: **Glucose is the #1 predictor**, "
            "followed by BMI and Age."
        )
        show_figure(
            FIGURES_DIR / "feature_importance.png",
            "Left: Logistic Regression uses coefficient magnitudes. Right: Decision Tree uses Gini impurity reduction."
        )

    # =========================================================
    # TAB 3: ABOUT
    # =========================================================
    with tab_about:
        st.subheader("ℹ️ About This Project")

        st.markdown("""
        ### What is this system?
        This is a **Diabetes Disease Prediction System** built as a BCA academic project.
        It predicts whether a patient is likely to be **diabetic** based on 8 medical measurements.

        ### Dataset
        - **Name:** Pima Indians Diabetes Database
        - **Rows:** 768 patients
        - **Features:** 8 medical measurements
        - **Target:** Diabetic (1) or Not Diabetic (0)

        ### Models Used
        | Model | Accuracy | Recall |
        |-------|----------|--------|
        | Logistic Regression | ~71% | ~50% |
        | Decision Tree | ~77% | ~76% |

        ### Key Features by Importance
        1. 🥇 Glucose
        2. 🥈 BMI
        3. 🥉 Age
        4. DiabetesPedigreeFunction
        5. Pregnancies

        ### ⚠️ Disclaimer
        This application is for **educational purposes only**.
        It is **not** a substitute for professional medical advice, diagnosis, or treatment.
        """)

        st.divider()
        st.markdown("Built with Python · Scikit-learn · Streamlit · Matplotlib")


if __name__ == "__main__":
    main()