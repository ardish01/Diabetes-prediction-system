# Diabetes Disease Prediction System

A beginner-friendly **Python data science** project that predicts whether a patient is likely to be **diabetic (1)** or **not diabetic (0)** using the classic **Pima Indians Diabetes** dataset. It includes data preprocessing, exploratory analysis, two machine learning algorithms, evaluation metrics, visualizations, and a **Streamlit** web interface.

---

## 1. Problem statement

**Diabetes** is a chronic disease that affects how the body processes blood sugar. Early identification of high-risk individuals can support better lifestyle and clinical follow-up. This project treats the task as **binary classification**:

- **Input:** Medical and demographic measurements (e.g. glucose, BMI, age).
- **Output:** Predicted class — **diabetic** or **not diabetic**, plus a **probability** for the positive class where the model supports it.

**Important:** This application is for **education and demonstration only**. It is **not** a substitute for professional medical advice, diagnosis, or treatment.

---

## 2. Dataset

- **Name:** Pima Indians Diabetes Database (UCI / public domain style redistribution).
- **Location in project:** `data/diabetes.csv` (copy your CSV here; same columns as Pima Indians Diabetes).
- **Rows:** 768 patients  
- **Features (8):** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
- **Target:** `Outcome` — `0` = not diabetic, `1` = diabetic

In this dataset, **zeros** in several columns (glucose, blood pressure, etc.) are often considered **missing or invalid** rather than true measurements. The code marks those zeros as missing and **imputes** them using **training-set medians** so the model is not leaked by future test information.

---

## 3. Algorithms used

### Logistic Regression

- **Type:** Linear model for classification.
- **Idea:** Learns weights for each feature; combines them with a **sigmoid** function to produce a probability between 0 and 1 for the positive class.
- **Pros:** Simple, fast, probabilities are easy to interpret.
- **Cons:** Assumes a roughly linear relationship between features and log-odds of the outcome (after scaling).

### Decision Tree Classifier

- **Type:** Non-linear model; learns **if–else rules** on features (e.g. “if Glucose > x then …”).
- **Idea:** Splits the data to maximize separation of classes; leaves give the predicted class (and class probabilities).
- **Pros:** Handles non-linear patterns, easy to visualize conceptually.
- **Cons:** Can overfit; this project uses **`max_depth`** and **`min_samples_leaf`** to limit complexity.

---

## 4. Project structure

```
diabetes prediction system/
├── data/
│   └── diabetes.csv          # Dataset (CSV)
├── figures/                  # Created when you run model.py (EDA + comparison plots)
├── artifacts/              # Created when you run model.py (saved models + scaler)
├── model.py                # Preprocessing, EDA, training, evaluation, saving artifacts
├── app.py                  # Streamlit user interface
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## 5. How to run the project

### Step 1: Python environment

Use **Python 3.10+** (3.9+ generally works). Open a terminal in the project folder:

```bash
cd "c:\Users\aardi\Desktop\diabetes prediction system"
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Train models and generate figures

This runs preprocessing, EDA exports, training, evaluation, plots, and saves files under `artifacts/` and `figures/`:

```bash
python model.py
```

You should see printed **accuracy**, **precision**, **recall**, **confusion matrix**, and classification reports for both models.

### Step 4: Launch the Streamlit app

```bash
streamlit run app.py
```

Your browser will open (or follow the URL shown in the terminal). Enter values and click **Predict** to see **Diabetic / Not diabetic** plus **probability** for each model.

---

## 6. What each part of the pipeline does

| Step | Description |
|------|-------------|
| **Missing / invalid values** | Selected columns: `0` → missing; fill with **median from training split only**. |
| **Scaling** | `StandardScaler` fit on **training** data only; same transform applied to test and app input. |
| **Train / test split** | 80% train, 20% test, **stratified** on `Outcome` so class balance is similar in both sets. |
| **EDA** | Summary stats saved to `figures/summary_statistics.csv`; heatmap, histograms, outcome boxplots as PNG files. |
| **Evaluation** | Accuracy, confusion matrix, precision, recall (and full classification report in the console). |

---

## 7. Visualizations (after `python model.py`)

| File | What it shows |
|------|----------------|
| `figures/correlation_heatmap.png` | Correlations between features and outcome |
| `figures/feature_distributions.png` | Histograms of each feature |
| `figures/outcome_comparison.png` | Boxplots: diabetic vs non-diabetic for key variables |
| `figures/model_comparison.png` | Bar chart: accuracy, precision, recall for both models |
| `figures/feature_importance.png` | Logistic \|coefficients\| vs tree feature importance |

---

## 8. Tips for viva / oral defense

1. **Problem:** Binary classification to support screening-style risk flags from tabular medical features — not a diagnostic tool.
2. **Data issues:** Invalid zeros imputed with **training medians**; scaler fit on **train only** to avoid leakage.
3. **Why two models?** Logistic regression gives smooth **probabilities** and a linear baseline; decision trees capture **non-linear** thresholds (e.g. high glucose).
4. **Metrics:** **Accuracy** is overall correctness; **precision** matters if false alarms are costly; **recall** matters if missing diabetics is costly; **confusion matrix** shows TP/TN/FP/FN counts.
5. **UI:** Streamlit collects the same eight features as training; preprocessing matches `model.py` before `scaler.transform` and `predict_proba`.

---

## 9. Troubleshooting

- **`Model files not found` in Streamlit:** Run `python model.py` first so `artifacts/` is populated.
- **Import errors:** Re-run `pip install -r requirements.txt` inside the environment you use to run Streamlit.
- **Different results:** Fixed `random_state=42` is used for split and models; small changes in sklearn version can cause tiny numerical differences.

---

## 10. License and ethics

Dataset credits: original Pima Indians Diabetes study / UCI Machine Learning Repository (commonly used in teaching). Use this codebase for **learning**; do not present outputs as clinical fact without expert review.
