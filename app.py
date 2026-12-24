import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

DIR = Path(__file__).parent
st.set_page_config(page_title="Prediksi Kuat Tekan Beton", page_icon="🧱")


@st.cache_resource
def muat_model():
    return joblib.load(DIR / "model.joblib")


@st.cache_data
def muat_info():
    return json.loads((DIR / "model_info.json").read_text())


st.title("Prediksi Kuat Tekan Beton")
st.write("Masukkan komposisi campuran per 1 m³ beton dan umurnya.")

try:
    model, info = muat_model(), muat_info()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {Path(e.filename).name}. Jalankan train.py lebih dulu.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat (periksa versi library): {e}")
    st.stop()

# nama kolom: (label, batas maksimum input)
INPUT = {
    "semen": ("Semen (kg/m³)", 1000.0),
    "slag": ("Terak tanur tinggi (kg/m³)", 600.0),
    "fly_ash": ("Abu terbang (kg/m³)", 400.0),
    "air": ("Air (kg/m³)", 400.0),
    "superplasticizer": ("Zat pengencer / superplasticizer (kg/m³)", 60.0),
    "agregat_kasar": ("Agregat kasar (kg/m³)", 1500.0),
    "agregat_halus": ("Agregat halus (kg/m³)", 1500.0),
    "umur": ("Umur beton (hari)", 365.0),
}

with st.form("input"):
    kolom = st.columns(2)
    nilai = {}
    for i, (f, (label, maks)) in enumerate(INPUT.items()):
        nilai[f] = kolom[i % 2].number_input(
            label, min_value=0.0, max_value=maks,
            value=round(info["rentang"][f][2], 1), step=0.01, key=f)
    kirim = st.form_submit_button("Prediksi kuat tekan", type="primary")

if kirim:
    wajib = ["semen", "air", "agregat_kasar", "agregat_halus", "umur"]
    kosong = [INPUT[f][0] for f in wajib if nilai[f] <= 0]
    if kosong:
        st.error("Nilai harus lebih dari 0: " + ", ".join(kosong))
    else:
        luar = [f"{INPUT[f][0]}: {info['rentang'][f][0]:g} sampai {info['rentang'][f][1]:g}"
                for f in INPUT
                if not info["rentang"][f][0] <= nilai[f] <= info["rentang"][f][1]]
        if luar:
            st.warning("Di luar rentang data latih, hasil kurang dapat dipercaya. "
                       "Rentang data latih: " + "; ".join(luar))
        try:
            hasil = float(model.predict(pd.DataFrame([nilai]))[0])
            if hasil <= 0:
                raise ValueError("hasil tidak masuk akal (≤ 0 MPa)")
            st.success(f"Perkiraan kuat tekan: **{hasil:.2f} MPa**")
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")

st.subheader("Tentang model")
m = info["perbandingan"][info["algoritma"]]
st.write(f"Algoritma: {info['algoritma']}. Dataset: Concrete Compressive Strength "
         f"({info['jumlah_data']} baris setelah duplikat dihapus).")
for k, col in zip(["R2", "MAE", "RMSE"], st.columns(3)):
    col.metric(k, f"{m[k]:.3f}")
st.write("Tingkat kepentingan fitur")
st.bar_chart(pd.Series(info["penting"], name="kepentingan"), horizontal=True)

st.write("Perbandingan model")
st.dataframe(pd.DataFrame(info["perbandingan"]).T)
st.caption("CV R2 dari data latih; R2, MAE, dan RMSE dari data uji.")
