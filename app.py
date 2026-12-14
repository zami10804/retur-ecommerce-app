import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")
BASE = Path(__file__).resolve().parent  # file model dibaca dari folder yang sama dengan app.py


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "model_retur.joblib")
    with open(BASE / "model_meta.json") as f:
        meta = json.load(f)
    return model, meta


model, meta = load_artifacts()

LABELS = {
    "product_weight_kg": "Berat produk (kg)",
    "account_age_months": "Usia akun (bulan; 21 = lebih dari 20)",
    "promised_delivery_days": "Estimasi pengiriman dijanjikan (hari)",
    "warehouse_processing_hours": "Lama proses gudang (jam)",
    "customer_rating": "Rating pelanggan (1-5)",
    "delivery_attempts": "Jumlah percobaan pengiriman",
    "survey_satisfaction_score": "Skor kepuasan survei (1-10)",
    "order_amount_hike_pct": "Kenaikan nilai pesanan (%)",
    "support_contact_count": "Jumlah kontak ke layanan dukungan",
    "locker_distance_km": "Jarak ke loker (km)",
    "estimated_monthly_spend_usd": "Estimasi belanja bulanan (USD)",
    "order_month": "Bulan pemesanan (1-12)",
    "order_dayofweek": "Hari pemesanan (0=Senin ... 6=Minggu)",
    "customer_city": "Kota pelanggan",
    "customer_segment": "Segmen pelanggan",
    "delivery_status": "Status pengiriman",
    "product_category": "Kategori produk",
    "payment_method": "Metode pembayaran",
    "shipping_method": "Metode pengiriman",
    "preferred_contact_channel": "Saluran kontak pilihan",
    "order_priority": "Prioritas pesanan",
    "package_size": "Ukuran paket",
    "order_value_band": "Rentang nilai pesanan (USD)",
}
INTEGER_COLS = {"account_age_months", "promised_delivery_days", "customer_rating", "delivery_attempts",
                "support_contact_count", "order_month", "order_dayofweek"}

st.title("📦 Prediksi Pengajuan Retur Pesanan E-Commerce")
st.caption(f"Model: **{meta['model_name']}** · Metrik data uji: "
           + " · ".join(f"{k} {v:.3f}" for k, v in meta["metrics"].items()))

tab_pred, tab_info = st.tabs(["🔮 Prediksi", "ℹ️ Tentang Model & Fitur"])

with tab_pred:
    with st.form("form_input"):
        values = {}
        cols = st.columns(3)
        cat_features = list(meta["nominal"].items()) + list(meta["ordinal"].items())
        for i, (col, options) in enumerate(cat_features):
            values[col] = cols[i % 3].selectbox(LABELS.get(col, col), options)
        for i, (col, s) in enumerate(meta["numeric"].items()):
            box = cols[i % 3]
            if col in INTEGER_COLS:
                values[col] = box.number_input(LABELS.get(col, col), min_value=int(s["min"]),
                                               max_value=int(s["max"]), value=int(round(s["median"])), step=1)
            else:
                values[col] = box.number_input(LABELS.get(col, col), min_value=float(s["min"]),
                                               max_value=float(s["max"]), value=float(s["median"]))
        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        X_new = pd.DataFrame([values])[meta["feature_order"]]
        proba = float(model.predict_proba(X_new)[0, 1])
        pred = int(model.predict(X_new)[0])
        st.divider()
        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Probabilitas retur", f"{proba:.1%}")
            st.progress(proba)
        with r2:
            if pred == 1:
                st.error("⚠️ **Pesanan berpotensi DIAJUKAN RETUR.** Pertimbangkan tindak lanjut proaktif "
                         "(hubungi pelanggan, cek kualitas produk & pengiriman).")
            else:
                st.success("✅ **Pesanan diprediksi TIDAK diajukan retur.**")
        with st.expander("Lihat data input"):
            st.dataframe(X_new.T.rename(columns={0: "nilai"}).astype(str))

with tab_info:
    st.subheader("Fitur paling berpengaruh (permutation importance)")
    imp = pd.Series(meta["importance"]).sort_values()
    imp.index = [LABELS.get(i, i) for i in imp.index]
    st.bar_chart(imp, horizontal=True)
    st.markdown(
        """
**Catatan metodologi**
- Target: `return_requested` (1 = retur, 0 = tidak).
- `return_reason` **tidak dipakai** karena baru diketahui setelah retur diajukan (data leakage).
- Preprocessing (imputasi, encoding, scaling) dan oversampling tersimpan **di dalam Pipeline** bersama model.
- Rentang input pada form mengikuti nilai minimum dan maksimum di data latih.
"""
    )
