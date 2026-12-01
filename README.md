# Credit Default Risk Prediction Pipeline

An end-to-end, leakage-free machine learning pipeline predicting serious credit delinquency (`SeriousDlqin2yrs`) on the **Give Me Some Credit** dataset (150,000 borrowers, 6.68% positive class). Built with modular Scikit-Learn pipelines, stratified cross-validation, out-of-fold threshold optimization, and diagnostic error analysis.

## Key Results

### 1. 5-Fold Stratified Cross-Validation Leaderboard (`X_train`: 120,000 rows)
| Model | Train ROC-AUC | Val ROC-AUC | Train PR-AUC | Val PR-AUC | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | **0.8883** | **0.8644** | **0.4551** | **0.4004** | **3.00** |
| RandomForest | 0.8878 | 0.8635 | 0.4666 | 0.3957 | 10.57 |
| Baseline LogisticRegression | 0.8226 | 0.8218 | 0.3517 | 0.3515 | 9.71 |

### 2. Hyperparameter Tuning & Threshold Selection
* **Tuned Model:** `HistGradientBoostingClassifier` (`learning_rate=0.03`, `max_iter=200`, `max_leaf_nodes=15`, `min_samples_leaf=100`, `l2_regularization=5.0`) — **3-Fold CV PR-AUC: 0.4010**
* **Optimal Decision Threshold:** `0.2365` (selected via out-of-fold validation predictions maximizing F1 = `0.4445` instead of the naive `0.50` default on imbalanced data)

### 3. Final Held-Out Test Set Evaluation (`X_test`: 30,000 rows — evaluated once)
* **Test ROC-AUC:** `0.8689`
* **Test PR-AUC:** `0.4065`
* **Test F1-Score (Class 1):** `0.4444` (Precision: `0.4125`, Recall: `0.4818`)

**Confusion Matrix (`threshold = 0.2365`):**
| | Predicted No Default (0) | Predicted Default (1) |
| :--- | :---: | :---: |
| **Actual No Default (0)** | 26,619 (TN) | 1,376 (FP) |
| **Actual Default (1)** | 1,039 (FN) | 966 (TP) |

## Architecture & Engineering Decisions

```text
credit-default-risk-ml/
├── data/raw/                # Raw dataset directory (excluded via .gitignore)
├── models/                  # Serialized model + threshold artifact (excluded via .gitignore)
├── src/
│   ├── preprocessing.py     # Stratified split, sentinel cleaning, feature engineering, imputation & scaling
│   ├── train.py             # Leak-free 5-fold Stratified CV across linear & tree ensembles
│   └── evaluate.py          # RandomizedSearchCV tuning, OOF threshold optimization, error analysis & test eval
├── requirements.txt
└── README.md

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
python -m src.evaluate

