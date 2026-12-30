"""Baca data Kaggle dan pisahkan train, validation, test."""
from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from .features import prepare_features, FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]

def load_config():
    with (ROOT / "config/config.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)

def clean_training_data(df):
    """Bersihkan data secara deterministik tanpa mempelajari statistik."""
    required = set(FEATURES) | {"customerID", TARGET}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")
    clean = df.copy()
    for col in clean.select_dtypes(include=["object", "string"]).columns:
        clean[col] = clean[col].astype("string").str.strip().replace("", pd.NA)
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        clean[col] = pd.to_numeric(clean[col], errors="raise").astype("float64")
    if clean["customerID"].isna().any():
        raise ValueError("customerID tidak boleh kosong")
    if not clean[TARGET].isin(["Yes", "No"]).all():
        raise ValueError("Target Churn harus Yes atau No")
    clean = clean.drop_duplicates().copy()
    if clean["customerID"].duplicated().any():
        raise ValueError("Ada customerID duplikat dengan isi berbeda; periksa manual")
    # Gunakan kembali validasi fitur yang juga dipakai saat inferensi.
    prepare_features(clean)
    return clean.reset_index(drop=True)


def load_training_data(config):
    data_path = ROOT / config["paths"]["train_data"]
    df_raw = pd.read_csv(data_path)
    df_clean = clean_training_data(df_raw)

    X = prepare_features(df_clean)
    y = df_clean[TARGET].map({"No": 0, "Yes": 1}).astype(int)

    return X, y

def split_data(x, y, config):
    seed = config["random_state"]
    dev_x, test_x, dev_y, test_y = train_test_split(
        x, y, test_size=config["split"]["test_size"], stratify=y, random_state=seed)
    train_x, val_x, train_y, val_y = train_test_split(
        dev_x, dev_y, test_size=config["split"]["validation_size"],
        stratify=dev_y, random_state=seed)
    return (train_x, train_y), (val_x, val_y), (test_x, test_y)
