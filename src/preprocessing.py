import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

TARGET_COL = "SeriousDlqin2yrs"

PAST_DUE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Cleans domain sentinels and creates financial risk ratios without data leakage."""

    def fit(self, X, y=None):
        # Stateless row-level cleaning & ratios; nothing to learn from y or global stats
        return self

    def transform(self, X):
        df = X.copy()

        # 1. Replace impossible age=0 and legacy bureau codes (96, 98) with NaN
        df["age"] = df["age"].replace(0, np.nan)
        for col in PAST_DUE_COLS:
            df[col] = df[col].replace([96, 98], np.nan)

        # 2. Domain-engineered features (row-wise, zero leakage)
        # Severity-weighted delinquency score (90+ days late is far worse than 30 days)
        df["TotalDelinquencies"] = (
            df["NumberOfTime30-59DaysPastDueNotWorse"]
            + 2 * df["NumberOfTime60-89DaysPastDueNotWorse"]
            + 3 * df["NumberOfTimes90DaysLate"]
        )

        # Estimated monthly debt obligation & income per family member
        df["EstimatedMonthlyDebt"] = df["DebtRatio"] * df["MonthlyIncome"]
        df["IncomePerDependent"] = df["MonthlyIncome"] / (
            df["NumberOfDependents"] + 1.0
        )

        # Unsecured credit lines vs. real estate loans
        df["UnsecuredLines"] = (
            df["NumberOfOpenCreditLinesAndLoans"] - df["NumberRealEstateLoansOrLines"]
        ).clip(lower=0)

        return df


def load_and_split_data(
    csv_path="data/raw/cs-training.csv", test_size=0.2, random_state=42
):
    """Loads raw data and performs a stratified train/test split before any preprocessing."""
    df = pd.read_csv(csv_path, index_col=0)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def build_preprocessing_pipeline():
    """Constructs the end-to-end leakage-free feature engineering & scaling pipeline."""
    # All 10 original + 4 engineered columns are numerical
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_pipeline, slice(0, None))],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineering", CreditFeatureEngineer()),
            ("preprocessing", preprocessor),
        ]
    )
