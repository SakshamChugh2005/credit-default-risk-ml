import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessing_pipeline, load_and_split_data


def tune_hist_gb(X_train, y_train):
    """Tunes HistGradientBoostingClassifier on X_train using RandomizedSearchCV."""
    pipe = Pipeline(
        steps=[
            ("prep", build_preprocessing_pipeline()),
            ("clf", HistGradientBoostingClassifier(random_state=42)),
        ]
    )

    param_distributions = {
        "clf__learning_rate": [0.02, 0.03, 0.05, 0.08],
        "clf__max_iter": [200, 300, 400],
        "clf__max_leaf_nodes": [15, 31, 63],
        "clf__min_samples_leaf": [30, 50, 100, 150],
        "clf__l2_regularization": [0.0, 0.1, 1.0, 5.0],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=15,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )

    search.fit(X_train, y_train)
    print("\n--- Best Hyperparameters (CV PR-AUC: {:.4f}) ---".format(search.best_score_))
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")

    return search.best_estimator_


def find_optimal_threshold(best_model, X_train, y_train):
    """Finds the probability threshold maximizing F1 using out-of-fold validation predictions."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        best_model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)

    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx]
    print(
        f"\n--- Optimal Validation Threshold: {best_thresh:.4f} "
        f"(Val F1: {f1_scores[best_idx]:.4f}, Precision: {precisions[best_idx]:.4f}, Recall: {recalls[best_idx]:.4f}) ---"
    )
    return best_thresh, oof_probs


def run_error_analysis(X_train, y_train, oof_probs, threshold):
    """Compares False Negatives (missed defaults) vs. True Positives on validation data."""
    analysis_df = X_train.copy()
    analysis_df["actual"] = y_train.values
    analysis_df["pred_prob"] = oof_probs
    analysis_df["pred_label"] = (oof_probs >= threshold).astype(int)

    true_positives = analysis_df[(analysis_df["actual"] == 1) & (analysis_df["pred_label"] == 1)]
    false_negatives = analysis_df[(analysis_df["actual"] == 1) & (analysis_df["pred_label"] == 0)]

    print(f"\n--- Error Analysis (Validation Set) ---")
    print(f"Caught Defaults (True Positives): {len(true_positives)}")
    print(f"Missed Defaults (False Negatives): {len(false_negatives)}")

    cols_to_compare = [
        "RevolvingUtilizationOfUnsecuredLines",
        "age",
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "DebtRatio",
        "MonthlyIncome",
    ]
    comparison = pd.DataFrame(
        {
            "True_Positives_Median": true_positives[cols_to_compare].median(),
            "False_Negatives_Median": false_negatives[cols_to_compare].median(),
        }
    )
    print("\nMedian Feature Profile (Caught vs. Missed Defaults):")
    print(comparison.round(2))


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()

    # 1. Hyperparameter tuning on X_train only
    best_model = tune_hist_gb(X_train, y_train)

    # 2. Threshold selection via out-of-fold validation predictions
    best_thresh, oof_probs = find_optimal_threshold(best_model, X_train, y_train)

    # 3. Error analysis on validation mistakes
    run_error_analysis(X_train, y_train, oof_probs, best_thresh)

    # 4. Final unbiased evaluation on held-out X_test (touched ONCE)
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= best_thresh).astype(int)

    print("\n==========================================")
    print("FINAL HELD-OUT TEST SET EVALUATION")
    print("==========================================")
    print(f"Test ROC-AUC : {roc_auc_score(y_test, test_probs):.4f}")
    print(f"Test PR-AUC  : {average_precision_score(y_test, test_probs):.4f}")
    print(f"Threshold    : {best_thresh:.4f}\n")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, test_preds))
    print("\nClassification Report:")
    print(classification_report(y_test, test_preds, digits=4))

    joblib.dump({"model": best_model, "threshold": best_thresh}, "models/final_credit_model.joblib")
    print("Saved tuned model + threshold to models/final_credit_model.joblib")
