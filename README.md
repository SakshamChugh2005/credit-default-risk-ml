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
```
1. **Zero Data Leakage:** `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` isolates 30,000 test borrowers before any transformations. All stateful transformers (`SimpleImputer` and `RobustScaler`) are encapsulated inside a Scikit-Learn `Pipeline` so statistics are learned strictly on training folds.
2. **Domain Cleaning & Feature Engineering (`CreditFeatureEngineer`):**
   * Converts impossible and bureau sentinel codes (`age == 0`, past-due codes `96` and `98`) into `NaN` rather than dropping rows or treating codes as literal counts.
   * Engineers `TotalDelinquencies` (severity-weighted late payments), `EstimatedMonthlyDebt`, `IncomePerDependent`, and `UnsecuredLines`.
3. **Outlier-Resistant Preprocessing:** Uses `SimpleImputer(strategy="median", add_indicator=True)` (preserving missingness signals across the 19.82% missing `MonthlyIncome` entries) paired with `RobustScaler()` to prevent extreme `DebtRatio` outliers from distorting feature scales.
4. **Error Analysis Insight:** Comparing caught defaults (True Positives) against missed defaults (False Negatives) on validation predictions showed the model reliably flags behavioral distress (median 100% revolving utilization and prior late payments), whereas missed cases exhibit clean historical payment profiles (median 53% utilization, 0 prior late payments) consistent with sudden external financial shocks.

## How to Run

1. **Setup Environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   ```
   2. **Place Data:** Download `cs-training.csv` from the Kaggle *Give Me Some Credit* competition into `data/raw/cs-training.csv`.
3. **Run Cross-Validation Comparison:**
   ```bash
   python -m src.train
   ```
   ```
   4. **Run Tuning, Threshold Optimization & Final Test Evaluation:**
   ```
   ```bash
      python -m src.evaluate
      ```
