import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessing_pipeline, load_and_split_data


def evaluate_models_cv(X_train, y_train):
    """Runs 5-fold Stratified CV across baseline and tree models without data leakage."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Baseline_LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=20,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            random_state=42,
        ),
    }

    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    results = []
    pipelines = {}

    for name, model in models.items():
        print(f"Training & cross-validating: {name}...")
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessing_pipeline()),
                ("clf", model),
            ]
        )

        cv_out = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=True,
        )

        results.append(
            {
                "Model": name,
                "Train_ROC_AUC": cv_out["train_roc_auc"].mean(),
                "Val_ROC_AUC": cv_out["test_roc_auc"].mean(),
                "Train_PR_AUC": cv_out["train_pr_auc"].mean(),
                "Val_PR_AUC": cv_out["test_pr_auc"].mean(),
                "Fit_Time_Sec": cv_out["fit_time"].mean(),
            }
        )
        pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values(by="Val_PR_AUC", ascending=False)
    return results_df, pipelines


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    results_df, pipelines = evaluate_models_cv(X_train, y_train)

    print("\n--- 5-Fold Stratified CV Leaderboard ---")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Fit the top-performing model on the full training set (still never touching X_test!)
    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = pipelines[best_model_name]
    best_pipeline.fit(X_train, y_train)

    joblib.dump(best_pipeline, "models/best_model.joblib")
    print(f"\nSaved best model ({best_model_name}) to models/best_model.joblib")
