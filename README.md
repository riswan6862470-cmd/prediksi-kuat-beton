# Prediksi Kuat Tekan Beton

Aplikasi Streamlit untuk memperkirakan kuat tekan beton (MPa) dari 8 atribut campuran.

## Cara menjalankan
Gunakan Python 3.12.

    pip install -r requirements.txt
    python train.py        # opsional, membuat ulang model
    streamlit run app.py

## Model
- Dataset: Concrete Compressive Strength (I-Cheng Yeh, UCI), 1030 baris, 1005 setelah duplikat dihapus
- Pipeline (joblib): SimpleImputer, StandardScaler, GradientBoostingRegressor
- Pembagian data 80:20, random_state=42; model dipilih dengan 5-fold CV pada data latih

| Model | CV R² | R² uji | MAE | RMSE |
|---|---|---|---|---|
| Linear Regression | 0,590 | 0,580 | 8,896 | 11,192 |
| Random Forest | 0,886 | 0,912 | 3,470 | 5,124 |
| Gradient Boosting | 0,915 | 0,943 | 2,696 | 4,143 |

## Versi library
Python 3.12.3, scikit-learn 1.7.2, pandas 2.3.3, numpy 2.3.3, joblib 1.5.2, streamlit 1.50.0
