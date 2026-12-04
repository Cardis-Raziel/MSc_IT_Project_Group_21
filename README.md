# MSc IT Project — Group 21: Diabetes Risk Screening

An MSc IT group project (University of the West of Scotland) that builds and evaluates machine-learning models for early-stage diabetes risk screening from self-reported symptoms, and prepares the chosen models for deployment.

All the analysis is in one Jupyter notebook: [`Diabetes_Risk_ScreeningONE.ipynb`](Diabetes_Risk_ScreeningONE.ipynb).

## What the notebook does

The notebook runs five strands of work on the same data:

| Strand | Focus | Main outputs |
|---|---|---|
| 1. Feature reduction | Chi², mutual information and random-forest selectors (top 8 and top 5 symptoms) compared with the full 16-feature baseline | Recall retention per feature variant |
| 2. Model comparison | Logistic regression, SVM, decision tree, random forest and XGBoost, each tuned with `GridSearchCV` inside the folds | Accuracy, recall, macro-F1 and ROC-AUC per model |
| 3. Cost-sensitive learning and explainability | XGBoost with false-negative weights from 1 to 10, SHAP feature attributions, and Kendall τ rank stability | Recall/FPR trade-off curves, SHAP waterfall plots |
| 4. Threshold calibration | Threshold sweep to reach ≥ 95% recall, Brier score, and a "deferred" uncertainty band for borderline cases | Operating threshold and deferral-rate trade-off |
| 5. Deployment | Export of the tuned models to `joblib`, `pickle` and ONNX, prediction-equivalence checks, and latency, memory and storage profiling | `artifacts/` folder with the serialised models |

### Duplicate records

The dataset has 520 rows but only 251 unique symptom patterns, so 269 rows are duplicates. A normal row-level split can put identical records in both the training and test folds, which inflates the scores. So the notebook runs every strand twice:

- **Row split**: `StratifiedKFold` (10 folds), the standard approach that lets duplicates leak.
- **Pattern split**: `StratifiedGroupKFold` (10 folds), grouped by symptom pattern so that no pattern appears in both training and test data.

The gap between the two splits measures how much duplication inflates each model's performance.

## Dataset

- **File:** `diabetes_data_upload.csv` (not included in this repository)
- **Source:** [Early Stage Diabetes Risk Prediction dataset, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset)
- **Shape:** 520 rows × 17 columns: `Age`, `Gender`, 14 Yes/No symptom columns (e.g. `Polyuria`, `Polydipsia`, `sudden weight loss`) and the target `class` (Positive/Negative)

The notebook encodes Yes/No as 1/0, Male/Female as 1/0 and Positive/Negative as 1/0. `Age` stays numeric.

## How to run the notebook

### Option A — Google Colab (recommended)

The notebook was written for and run in Colab, so this is the simplest way to run it.

1. Download `diabetes_data_upload.csv` from the UCI link above.
2. Open [Google Colab](https://colab.research.google.com/), choose **File → Open notebook → GitHub**, and paste this repository's URL. You can also upload `Diabetes_Risk_ScreeningONE.ipynb` directly.
3. Run the first cell. A **Choose Files** button appears: select `diabetes_data_upload.csv`.
4. Run the remaining cells **in order from top to bottom** (Shift + Enter). The fourth cell installs the extra packages Colab lacks (`shap`, `skl2onnx`, `onnxmltools`, `onnxruntime`).
5. The deployment cells write the exported models to an `artifacts/` folder. To keep them, download that folder from Colab's file panel before the session ends.

### Option B — Local Jupyter

1. Install Python 3.11 or later (the notebook was last run on Python 3.13).
2. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/Cardis-Raziel/MSc_IT_Project_Group_21.git
   cd MSc_IT_Project_Group_21
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   jupyter notebook
   ```

3. Put `diabetes_data_upload.csv` in the same folder as the notebook.
4. Local Jupyter has no Colab upload widget, so you need to edit the first cell before running it. Delete these lines:

   ```python
   from google.colab import files
   uploaded = files.upload()
   ```

   The next line, `pd.read_csv('diabetes_data_upload.csv')`, then reads the file straight from the folder.
5. Run the cells in order from top to bottom.

### Things to know before running

- **Run the cells in order.** Later cells use variables made by earlier ones, such as `X`, `y`, `folds_by_name`, `s1`–`s4`, `final` and `onnx_paths`. Several cells check for these first and stop with a message that names the missing variable and the cell to re-run.
- **There is a stray cell (cell 13) that contains only `a`.** It raises a `NameError`, so **Runtime → Run all** stops there. Skip it, or delete it before using Run all.
- **Some cells take a long time.** The model-tuning cells, especially "CELL C" near the end with the widened grids, can take several minutes on a free Colab runtime.
- **The hardware-record cell ("CELL A") reads `/proc/cpuinfo`.** This works on Colab and Linux but not on Windows or macOS. Skip it when running locally on those systems.
- Results are reproducible with `RANDOM_STATE = 42`.

## Environment used for the recorded results

The notebook records its own environment, captured on Google Colab (Linux, Intel Xeon @ 2.20 GHz, 2 logical cores, 12.7 GB RAM):

| Package | Version |
|---|---|
| Python | 3.13.18 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| xgboost | 3.4.1 |
| shap | 0.54.1 |
| scipy | 1.16.3 |
| matplotlib | 3.10.0 |
| seaborn | 0.13.2 |
| onnx | 1.23.2 |
| onnxruntime | 1.32.0 |
| skl2onnx | 1.20.0 |
| onnxmltools | 1.16.0 |
| joblib | 1.6.0 |
| psutil | 5.9.5 |

`requirements.txt` pins these same versions.

## Repository contents

```
├── Diabetes_Risk_ScreeningONE.ipynb   # full analysis notebook
├── requirements.txt                   # pinned Python dependencies
└── README.md
```

## Disclaimer

This is an academic project. The models are a screening-research prototype, not a medical device, and must not be used for diagnosis.
