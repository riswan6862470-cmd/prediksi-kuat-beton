"""Latih, evaluasi, dan simpan pipeline regresi kuat tekan beton."""
import json, platform
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FITUR = ["semen", "slag", "fly_ash", "air", "superplasticizer",
         "agregat_kasar", "agregat_halus", "umur"]

df = pd.read_excel("Concrete_Data.xls")
df.columns = FITUR + ["kuat_tekan"]
df = df.drop_duplicates()
X, y = df[FITUR], df["kuat_tekan"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def buat(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()), ("model", model)])

kandidat = {"Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=300, max_depth=4, learning_rate=0.1, random_state=42)}
cv = KFold(5, shuffle=True, random_state=42)
hasil = {}
for nama, m in kandidat.items():
    cv_r2 = cross_val_score(buat(m), X_train, y_train, cv=cv, scoring="r2").mean()
    pred = buat(m).fit(X_train, y_train).predict(X_test)
    hasil[nama] = {"CV R2": round(float(cv_r2), 4),
                   "R2": round(float(r2_score(y_test, pred)), 4),
                   "MAE": round(float(mean_absolute_error(y_test, pred)), 3),
                   "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3)}

# Pemilihan model memakai cross-validation data latih, bukan data uji
terbaik = max(hasil, key=lambda n: hasil[n]["CV R2"])
pipeline = buat(kandidat[terbaik]).fit(X_train, y_train)
joblib.dump(pipeline, "model.joblib", compress=3)

info = {"algoritma": terbaik, "jumlah_data": len(df), "perbandingan": hasil,
        "rentang": {f: [float(X_train[f].min()), float(X_train[f].max()),
                        float(X_train[f].median())] for f in FITUR},
        "penting": dict(zip(FITUR, pipeline["model"].feature_importances_.round(4).tolist()))
                   if hasattr(pipeline["model"], "feature_importances_") else {},
        "versi": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                  "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__}}
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=2)
print(json.dumps(info, indent=2))
