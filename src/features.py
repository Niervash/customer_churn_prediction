"""Fitur Telco Kaggle dan preprocessing yang dipelajari saat training."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
               "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
               "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"

def prepare_features(df):
    missing = sorted(set(FEATURES) - set(df.columns))
    if missing:
        raise ValueError(f"Kolom fitur tidak ditemukan: {missing}")
    x = df[FEATURES].copy()
    for col in NUMERIC:
        # TotalCharges dapat berisi spasi untuk pelanggan baru.
        x[col] = pd.to_numeric(x[col].replace(r"^\s*$", float("nan"), regex=True), errors="raise")
        if (x[col].dropna() < 0).any() or (x[col] == float("inf")).any():
            raise ValueError(f"{col} harus nonnegatif dan berhingga")
    for col in CATEGORICAL:
        x[col] = x[col].map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else float("nan"))
    return x

class FeatureBuild:
    """Menyiapkan langkah transformasi numerik dan kategorikal."""

    @staticmethod
    def numeric_pipeline():
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        pipeline = Pipeline([
            ("impute", imputer),
            ("scale", scaler),
        ])

        return pipeline

    @staticmethod
    def categorical_pipeline():
        imputer = SimpleImputer(strategy="most_frequent")
        encoder = OneHotEncoder(handle_unknown="ignore")

        pipeline = Pipeline([
            ("impute", imputer),
            ("encode", encoder),
        ])

        return pipeline

    @staticmethod
    def preprocessing():
        numeric = FeatureBuild.numeric_pipeline()
        categorical = FeatureBuild.categorical_pipeline()

        preprocessing = ColumnTransformer([
            ("numeric", numeric, NUMERIC),
            ("category", categorical, CATEGORICAL),
        ])

        return preprocessing


def make_pipeline(estimator):
    preprocessing = FeatureBuild.preprocessing()

    pipeline = Pipeline([
        ("preprocess", preprocessing),
        ("model", estimator),
    ])

    return pipeline
