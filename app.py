"""Dashboard prediksi churn. Jalankan setelah model dilatih."""
import joblib
import pandas as pd
import streamlit as st

from src.data_prep import ROOT, load_config
from src.features import prepare_features


# Model loading
def load_model(config):
    model_path = ROOT / config["paths"]["model"]
    if not model_path.exists():
        raise FileNotFoundError("Latih model dahulu dengan python -m src.train")

    # Muat hanya model lokal yang dibuat sendiri atau dipercaya.
    model = joblib.load(model_path)
    return model


# Data loading
def load_input_data(uploaded, config):
    if uploaded is None:
        st.info("Mode demo: 200 baris dari dataset pelatihan. Unggah data baru untuk inferensi nyata.")
        data_path = ROOT / config["paths"]["prediction_data"]
        df = pd.read_csv(data_path).head(200).drop(columns=["Churn"], errors="ignore")
    else:
        df = pd.read_csv(uploaded)

    if df.empty:
        raise ValueError("CSV kosong")

    return df


# Prediction
def predict_churn(model, df, threshold):
    features = prepare_features(df)
    probabilities = model.predict_proba(features)[:, 1]

    # Pertahankan ID pelanggan jika tersedia.
    id_columns = [col for col in ["customerID", "customer_id"] if col in df.columns]
    result = df[id_columns].copy()
    result["churn_probability"] = probabilities

    high_risk = result["churn_probability"].ge(threshold)
    result["risk"] = high_risk.map({True: "Tinggi", False: "Rendah"})

    return result


# Dashboard visualization
def show_dashboard(result):
    total_customers = len(result)
    high_risk_count = int(result["risk"].eq("Tinggi").sum())

    col_1, col_2 = st.columns(2)
    col_1.metric("Jumlah pelanggan", total_customers)
    col_2.metric("Risiko tinggi", high_risk_count)

    st.subheader("Distribusi skor churn")
    counts = result["churn_probability"].value_counts(bins=5).sort_index()
    counts.index = counts.index.astype(str)
    st.bar_chart(counts)

    st.subheader("Hasil prediksi")
    sorted_result = result.sort_values("churn_probability", ascending=False)
    st.dataframe(sorted_result)

    csv_data = sorted_result.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh prediksi",
        data=csv_data,
        file_name="churn_predictions.csv",
        mime="text/csv",
    )


# Main application
def main():
    st.set_page_config(page_title="Prediksi Customer Churn", layout="wide")
    st.title("Dashboard Prediksi Churn Pelanggan")

    config = load_config()
    try:
        model = load_model(config)
    except (OSError, ValueError) as exc:
        st.warning(str(exc))
        return

    uploaded = st.file_uploader("Unggah CSV pelanggan baru", type=["csv"])
    threshold = st.slider(
        "Ambang risiko tinggi", 0.05, 0.95, float(config["threshold"]), 0.05
    )

    try:
        df = load_input_data(uploaded, config)
        result = predict_churn(model, df, threshold)
    except (ValueError, TypeError, OSError) as exc:
        st.error(str(exc))
        return

    show_dashboard(result)
    st.caption("Model dilatih pada dataset sampel IBM Telco. Skor perlu divalidasi pada data bisnis nyata.")


if __name__ == "__main__":
    main()
