"""
Diabetes Disease Prediction — machine learning pipeline.

This module loads the Pima Indians Diabetes dataset, preprocesses it,
runs exploratory analysis, trains Logistic Regression and Decision Tree
models, evaluates them, saves figures, and stores trained models for the Streamlit app.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Paths (project root = folder containing this file)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "diabetes.csv"
FIGURES_DIR = ROOT_DIR / "figures"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

# Columns where a value of 0 is treated as missing (not plausible biologically)
# — common practice for this dataset (see UCI / medical literature).
ZERO_AS_MISSING_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

RANDOM_STATE = 42


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the diabetes CSV into a DataFrame."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Place diabetes.csv in the project data/ folder."
        )
    df = pd.read_csv(csv_path)
    return df


def replace_zeros_with_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mark implausible zeros as missing (NaN). Imputation is done after the
    train/test split using training-set medians only (avoids data leakage).
    """
    df = df.copy()
    for col in ZERO_AS_MISSING_COLS:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
    return df


def impute_with_train_median(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Fill missing values using the median of each column from X_train only."""
    medians = X_train.median(numeric_only=True)
    X_train_imp = X_train.fillna(medians)
    X_test_imp = X_test.fillna(medians)
    return X_train_imp, X_test_imp, medians


def eda_summary_and_plots(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """
    Exploratory Data Analysis: summary statistics and core visualizations.
    Saves PNG files to figures/ for reports or viva.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Summary statistics ---
    summary = df.describe()
    summary_path = out_dir / "summary_statistics.csv"
    summary.to_csv(summary_path)
    print("\n=== Summary statistics (saved to figures/summary_statistics.csv) ===")
    print(summary)

    feature_cols = [c for c in df.columns if c != "Outcome"]

    # --- Correlation heatmap (matplotlib only) ---
    corr = df[feature_cols + ["Outcome"]].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation heatmap (features + Outcome)")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    # --- Distribution of key features (histograms) ---
    n_features = len(feature_cols)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(feature_cols):
        ax = axes[i]
        df[col].hist(bins=20, ax=ax, color="steelblue", edgecolor="white")
        ax.set_title(f"Distribution: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    for j in range(len(feature_cols), len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Feature distributions", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / "feature_distributions.png", dpi=150)
    plt.close()

    # --- Outcome comparison: boxplots for a few important variables ---
    compare_cols = ["Glucose", "BMI", "Age", "Insulin"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()
    for ax, col in zip(axes, compare_cols):
        if col not in df.columns:
            continue
        d0 = df.loc[df["Outcome"] == 0, col]
        d1 = df.loc[df["Outcome"] == 1, col]
        ax.boxplot([d0.dropna(), d1.dropna()])
        ax.set_xticklabels(["Non-diabetic (0)", "Diabetic (1)"])
        ax.set_title(f"{col} by outcome")
        ax.set_ylabel(col)
    plt.suptitle("Outcome comparison (diabetic vs non-diabetic)", y=1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "outcome_comparison.png", dpi=150)
    plt.close()

    print(f"\nEDA plots saved under: {out_dir}")


def split_impute_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
):
    """
    Split features/target, impute missing values from train medians, then
    standardize features (fit scaler only on training data).
    """
    feature_cols = [c for c in df.columns if c != "Outcome"]
    X = df[feature_cols]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    X_train, X_test, train_medians = impute_with_train_median(X_train, X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler,
        train_medians,
        feature_cols,
    )


def train_logistic_regression(X_train_scaled, y_train) -> LogisticRegression:
    """Train Logistic Regression (linear model for binary classification)."""
    model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)
    return model


def train_decision_tree(X_train_scaled, y_train) -> DecisionTreeClassifier:
    """Train Decision Tree with depth limit to reduce overfitting."""
    model = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_scaled, y_train)
    return model


def evaluate_model(name: str, model, X_test_scaled, y_test) -> dict:
    """Compute accuracy, confusion matrix, precision, and recall."""
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n--- {name} ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print("Confusion matrix [[TN, FP],\n                    [FN, TP]]:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return {
        "name": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "confusion_matrix": cm,
        "y_pred": y_pred,
    }


def plot_model_comparison(results: list[dict], out_dir: Path = FIGURES_DIR) -> None:
    """Bar chart comparing accuracy, precision, and recall across models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [r["name"] for r in results]
    x = np.arange(len(names))
    width = 0.25

    acc = [r["accuracy"] for r in results]
    prec = [r["precision"] for r in results]
    rec = [r["recall"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, acc, width, label="Accuracy")
    ax.bar(x, prec, width, label="Precision")
    ax.bar(x + width, rec, width, label="Recall")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=150)
    plt.close()
    print(f"\nModel comparison plot saved: {out_dir / 'model_comparison.png'}")


def plot_feature_importance(
    lr_model: LogisticRegression,
    dt_model: DecisionTreeClassifier,
    feature_names: list[str],
    out_dir: Path = FIGURES_DIR,
) -> None:
    """
    Show "important" features: absolute logistic coefficients vs tree feature importance.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Logistic Regression: magnitude of coefficients (standardized inputs).
    lr_imp = np.abs(lr_model.coef_.ravel())
    dt_imp = dt_model.feature_importances_

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    order_lr = np.argsort(lr_imp)[::-1]
    axes[0].barh(np.array(feature_names)[order_lr][::-1], lr_imp[order_lr][::-1], color="teal")
    axes[0].set_title("Logistic Regression (|coefficient|)")
    axes[0].set_xlabel("Magnitude")

    order_dt = np.argsort(dt_imp)[::-1]
    axes[1].barh(np.array(feature_names)[order_dt][::-1], dt_imp[order_dt][::-1], color="coral")
    axes[1].set_title("Decision Tree (feature importance)")
    axes[1].set_xlabel("Importance")

    plt.suptitle("Important features by model", y=1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close()
    print(f"Feature importance plot saved: {out_dir / 'feature_importance.png'}")


def save_artifacts(
    scaler,
    lr_model,
    dt_model,
    feature_cols: list[str],
    train_medians: pd.Series,
) -> None:
    """Save fitted scaler, imputation values, and models for the Streamlit app."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.joblib")
    joblib.dump(lr_model, ARTIFACTS_DIR / "logistic_regression.joblib")
    joblib.dump(dt_model, ARTIFACTS_DIR / "decision_tree.joblib")
    joblib.dump(feature_cols, ARTIFACTS_DIR / "feature_columns.joblib")
    joblib.dump(train_medians, ARTIFACTS_DIR / "train_medians.joblib")
    print(f"\nArtifacts saved under: {ARTIFACTS_DIR}")


def run_full_pipeline():
    """Execute load → clean → EDA → train → evaluate → visualize → save."""
    df_raw = load_dataset()
    print(f"Loaded data: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")

    # For EDA we impute with column medians after marking bad zeros as missing (exploratory only).
    df_eda = replace_zeros_with_missing(df_raw)
    df_eda = df_eda.fillna(df_eda.median(numeric_only=True))
    eda_summary_and_plots(df_eda)

    # Modeling pipeline: zeros → missing → split → median impute (train only) → scale.
    df_model = replace_zeros_with_missing(df_raw)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler,
        train_medians,
        feature_cols,
    ) = split_impute_scale(df_model)

    lr = train_logistic_regression(X_train_scaled, y_train)
    dt = train_decision_tree(X_train_scaled, y_train)

    res_lr = evaluate_model("Logistic Regression", lr, X_test_scaled, y_test)
    res_dt = evaluate_model("Decision Tree", dt, X_test_scaled, y_test)

    plot_model_comparison([res_lr, res_dt])
    plot_feature_importance(lr, dt, feature_cols)

    save_artifacts(scaler, lr, dt, feature_cols, train_medians)

    return df_eda, lr, dt, scaler, feature_cols, train_medians


if __name__ == "__main__":
    run_full_pipeline()
