# Industrial AI — Predictive Maintenance System

**Machine failure classification and explainable AI for industrial operating conditions**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-245B78)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Explainable AI](https://img.shields.io/badge/XAI-TreeSHAP-168477)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://industrial-ai-maintenance.streamlit.app)


A personal AI engineering portfolio project that classifies machine failure conditions using the AI4I 2020 synthetic dataset. It combines physics-informed feature engineering, imbalanced classification, model selection and a Streamlit dashboard with local TreeSHAP explanations.

The goal is to improve failure detection while controlling false alarms, and to make individual model predictions interpretable. This is an offline educational prototype, not a production monitoring system.

## Highlights

- Four classifier families: Logistic Regression, Decision Tree, Random Forest and XGBoost.
- Three physics-derived features calculated consistently during training and inference.
- Stratified five-fold cross-validation and randomized hyperparameter search.
- Validation-based F2 threshold optimization with a 50% precision target when feasible.
- Interactive dashboard with failure scores, alerts, global feature importance, model metrics and session prediction history.
- Native XGBoost TreeSHAP explanations, numerical additivity checks and CSV export options.
- Portable XGBoost JSON model export with separately stored fitted preprocessing.

## Results

The optimized model is **XGBoost + Feature Engineering**, selected using validation F2-score. Its decision threshold is approximately **0.1917** (19.2% when rounded in the dashboard).

| Metric | Baseline: Decision Tree | Optimized: XGBoost + FE |
|---|---:|---:|
| Precision | 63.3% | **78.7%** |
| Recall | 55.9% | **86.8%** |
| F1-score | 59.4% | **82.5%** |
| Balanced accuracy | 77.4% | **93.0%** |
| Average precision | 61.4% | **84.9%** |
| F2-score | Not reported | **85.0%** |

Recall increased by 30.9 percentage points and F1-score by 23.1 percentage points. Results are from the documented training run; displayed baseline metrics are rounded. The same test partition had already been consulted during baseline development, so this is an **exploratory reused benchmark**, not a new independent validation.

### Confusion matrix — optimized model

| Actual class | No alert | Alert |
|---|---:|---:|
| No failure | 1,916 (TN) | 16 (FP) |
| Failure | 9 (FN) | 59 (TP) |

The model identified 59 of 68 failure cases among 2,000 benchmark observations. Overall accuracy was 98.75%, but recall, precision and F-scores are more informative because failures are rare. Nine failures remained undetected.

![Model metrics and confusion matrix](docs/images/model-metrics.jpg)

## Dataset

[AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i)

- 10,000 synthetic observations; binary target: `Machine failure` (0 = no failure, 1 = failure).
- Six raw input variables: product type, air temperature (K), process temperature (K), rotational speed (rpm), torque (Nm) and tool wear (min).
- Record identifiers (`UID`, `Product ID`) and failure-mode labels (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded from the inputs to avoid shortcut learning and target leakage.

### Physics-informed feature engineering

| Derived feature | Formula | Unit |
|---|---|---|
| Mechanical power | `torque × rpm × 2π / 60` | W |
| Temperature difference | `process temperature − air temperature` | K |
| Wear-torque interaction | `tool wear × torque` | min·Nm |

The wear-torque product is an engineered interaction, not a direct energy measurement. These row-wise transformations require no target labels or fitted statistics. The dashboard accepts the six original inputs and computes the derived features automatically when enabled.

## Machine learning methodology

1. Split the data into stratified training (60%), validation (20%) and test (20%) partitions with seed 42.
2. Fit one-hot encoding and numerical scaling inside scikit-learn pipelines to keep preprocessing within the training folds.
3. Use `RandomizedSearchCV` with five stratified folds and average precision as the search metric (up to 12 configurations per classifier family).
4. Select the decision threshold and classifier on the validation set by maximizing F2, targeting at least 50% precision where feasible.
5. Evaluate the selected model on the reused test benchmark; export metrics and model artifacts from the same training run.

### Validation comparison

| Model | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|
| XGBoost + FE | 86.15% | 82.35% | 84.21% | **83.09%** |
| Random Forest + FE | 93.22% | 80.88% | 86.61% | 83.08% |
| Decision Tree + FE | 93.22% | 80.88% | 86.61% | 83.08% |
| Decision Tree V1, retuned | 60.27% | 64.71% | 62.41% | 63.77% |
| Decision Tree V1, fixed | 73.58% | 57.35% | 64.46% | 60.00% |
| Logistic Regression + FE | 50.00% | 39.71% | 44.26% | 41.41% |

XGBoost narrowly won under the chosen F2 criterion; Random Forest and Decision Tree with engineered features were effectively tied and had better validation precision and F1. The improvement over V1 reflects multiple changes, including feature engineering, hyperparameter tuning and threshold selection; it cannot be attributed to a single technique without an ablation study.

## Dashboard and explainable AI

The application has five tabs:

| Tab | Purpose |
|---|---|
| Dashboard | Enter operating conditions, load demo scenarios and view the failure score and threshold-based alert. |
| Explainable AI (SHAP) | Inspect signed local feature contributions, observed values and numerical reconstruction; export explanations as CSV. |
| Model insights | Review global feature importance, benchmark metrics, confusion matrix and validation comparisons. |
| Prediction history | Review up to 500 submitted scenarios in the current session and export the history as CSV. |
| About | Read the methodology, technology stack and project limitations. |

![Dashboard showing a low model score in the earlier V3 interface](docs/images/dashboard-v3.jpg)

### Local TreeSHAP

The dashboard uses XGBoost's native `Booster.predict(..., pred_contribs=True, approx_contribs=False)` on the same preprocessed observation used for inference. It does not require the separate `shap` package. Contributions are in log-odds, not percentage points. The application verifies that the baseline plus contributions equals the raw margin and that the sigmoid of this margin reconstructs the classifier score within numerical tolerance.

$$
z = \phi_0 + \sum_i \phi_i, \qquad s = \frac{1}{1+e^{-z}}
$$

Observed demonstration runs in the V4 dashboard:

| Input / output | Low-score example | Demanding example |
|---|---:|---:|
| Product type | M | M |
| Air / process temperature (K) | 300 / 310 | 300 / 310 |
| Rotational speed (rpm) | 1,500 | 1,400 |
| Torque (Nm) | 40 | 65 |
| Tool wear (min) | 120 | 220 |
| Reconstructed score | 0.0737% | 96.0438% |
| Decision | No alert | Failure alert |

The low-score screenshot used 120 minutes of wear (the Reset values), rather than the built-in Moderate example's 50 minutes. In the demanding example, mechanical power (+3.28041), wear-torque interaction (+2.20466), torque (+1.38254) and tool wear (+0.99865) had the largest positive SHAP contributions. These are model attributions, not verified physical causes.

![Local TreeSHAP explanation for the demanding example](docs/images/shap-demanding.jpg)

One-hot product-type contributions are summed for display; this is an aggregation, not a new grouped Shapley computation. Correlated and derived inputs may share attribution.

## Repository structure

The following layout is required for the current application. Exported artifacts must come from the same training run.

```text
Predictive-Maintenance-System/
├── README.md
├── app_v4_shap.py
├── Predictive_Maintenance_Model_V2.ipynb
├── v3_portable_artifacts/
│   ├── maintenance_model.joblib
│   ├── xgboost_model.json
│   ├── requirements.txt
│   ├── test_metrics.json
│   ├── validation_metrics.csv
│   └── cv_search.csv
└── docs/
    └── images/
        ├── dashboard-v3.jpg
        ├── model-metrics.jpg
        └── shap-demanding.jpg
```

The notebook and model files are separate from the documentation. Earlier app versions and the baseline notebook may be retained separately for comparison but are not needed to run V4.

## Getting started

### Run the dashboard locally (Windows PowerShell)

Use Python 3.12, the version used for the successful local dashboard run. Install the inference dependency versions exported by the training notebook rather than arbitrarily changing them.

From the repository root, with the trusted portable model artifacts in place:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r v3_portable_artifacts\requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app_v4_shap.py
```

Open `http://localhost:8501` if the browser does not open automatically. An existing compatible environment such as `.venv_v3` can be reused instead of creating `.venv`.

On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python` in place of the Windows executable path.

### Reproduce training and export

1. Open `Predictive_Maintenance_Model_V2.ipynb` in Google Colab and execute its cells in order. If automatic dataset retrieval fails, upload the official `ai4i2020.csv`.
2. The notebook produces `v3_artifacts/` and its original ZIP. The V4 dashboard expects the **portable** export, so run the following additional cell before downloading the files.

```python
import hashlib
import shutil
import zipfile
from pathlib import Path
import joblib
from xgboost import XGBClassifier
from google.colab import files

source = Path("v3_artifacts")
output = Path("v3_portable_artifacts")
output.mkdir(exist_ok=True)
bundle = joblib.load(source / "maintenance_model.joblib")
pipeline = bundle["pipeline"]
estimator = pipeline.named_steps["model"]

if not isinstance(estimator, XGBClassifier):
    raise RuntimeError("V4 TreeSHAP demo requires the selected XGBoost model.")

native = output / "xgboost_model.json"
estimator.save_model(str(native))
bundle["preprocessing"] = pipeline.named_steps["preprocessing"]
bundle["model_format"] = "xgboost-json"
bundle["native_sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
del bundle["pipeline"]
joblib.dump(bundle, output / "maintenance_model.joblib")

for name in ("requirements.txt", "test_metrics.json",
             "validation_metrics.csv", "cv_search.csv"):
    shutil.copy2(source / name, output / name)

with zipfile.ZipFile("maintenance_v3_portable.zip", "w",
                     compression=zipfile.ZIP_DEFLATED) as archive:
    for path in output.iterdir():
        if path.is_file():
            archive.write(path, arcname=f"{output.name}/{path.name}")
files.download("maintenance_v3_portable.zip")
```

3. Extract the ZIP beside `app_v4_shap.py`, keeping the `v3_portable_artifacts` directory intact. Run the local commands above.

The native JSON export avoids serializing the XGBoost estimator through Joblib across operating systems. The dashboard verifies its SHA-256 checksum, the scikit-learn version and the run ID of metric files. Only load Joblib files from trusted sources. Training in another environment can produce different model rankings or scores; local TreeSHAP in this implementation requires XGBoost.

## Technology stack

Python · NumPy · Pandas · Matplotlib · scikit-learn · XGBoost · Joblib · Streamlit · Altair · native TreeSHAP · Google Colab

## Limitations and next steps

- The dataset is synthetic and contains no live sensor stream. The task is condition-based binary classification, not forecasting failure time or remaining useful life.
- Scores are not calibrated failure probabilities, and no alert does not imply safe operation.
- The reused benchmark is exploratory; external, preferably real temporal data are needed for independent validation.
- SHAP explains model behavior rather than physical causality. Derived and correlated inputs complicate attribution.
- The dashboard is an educational prototype and must not be used for operational maintenance or safety decisions.
- Future work: independent validation, calibration, ablation studies, automated regression tests and public demo deployment.

## Reference

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. [DOI: 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C).

## Author

**Alessandro Galván Junquera**  
Artificial Intelligence Engineering student — FIME, Universidad Autónoma de Nuevo León (UANL), Mexico.  
[GitHub profile](https://github.com/sandrog15)
