"""Training UniChance: bersihkan data, bandingkan beberapa model regresi, simpan yang terbaik."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/Admission_Predict_Ver1.1.csv")
FEATURES = ["GRE Score", "TOEFL Score", "University Rating", "SOP", "LOR", "CGPA", "Research"]
TARGET = "Chance of Admit"

if not DATA.exists():
    sys.exit(f"Dataset tidak ditemukan: {DATA}\nUnduh dari Kaggle dan letakkan di folder data/.")

df = pd.read_csv(DATA)
df.columns = df.columns.str.strip()          # 'LOR ' -> 'LOR', 'Chance of Admit ' -> 'Chance of Admit'

# ---------------------- PEMBERSIHAN DATA ----------------------
n_awal = len(df)
df = df.drop(columns=["Serial No."], errors="ignore")   # nomor urut tidak berguna

# 1. Pastikan semua kolom berupa angka (teks aneh jadi kosong)
for c in FEATURES + [TARGET]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# 2. Buang nilai kosong
print("Nilai kosong per kolom:")
print(df[FEATURES + [TARGET]].isna().sum(), "\n")
df = df.dropna(subset=FEATURES + [TARGET])

# 3. Buang baris duplikat
print("Baris duplikat:", df.duplicated().sum())
df = df.drop_duplicates()

# 4. Buang nilai di luar rentang yang masuk akal
RANGES = {"GRE Score": (260, 340), "TOEFL Score": (0, 120), "University Rating": (1, 5),
          "SOP": (1, 5), "LOR": (1, 5), "CGPA": (0, 10), "Research": (0, 1), TARGET: (0, 1)}
for col, (lo, hi) in RANGES.items():
    df = df[df[col].between(lo, hi)]

print(f"Dibersihkan: {n_awal} -> {len(df)} baris\n")
# --------------------------------------------------------------

print(f"Data: {df.shape[0]} baris")
print(df[FEATURES + [TARGET]].describe().T[["min", "max", "mean"]].round(2), "\n")

X, y = df[FEATURES], df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

candidates = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                   max_depth=3, random_state=42),
}

results, best_name, best_cv, best_pipe = [], None, -np.inf, None
for name, model in candidates.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="r2").mean()
    pipe.fit(X_tr, y_tr)
    pred = np.clip(pipe.predict(X_te), 0, 1)
    row = {
        "model": name,
        "cv_r2": round(float(cv), 4),
        "test_r2": round(float(r2_score(y_te, pred)), 4),
        "test_mae": round(float(mean_absolute_error(y_te, pred)), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 4),
    }
    results.append(row)
    print(row)
    if cv > best_cv:
        best_name, best_cv, best_pipe = name, cv, pipe

print(f"\nModel terbaik: {best_name} (CV R2 = {best_cv:.4f})")
best_pipe.fit(X, y)                           # latih ulang dengan seluruh data
Path("model").mkdir(exist_ok=True)
joblib.dump(best_pipe, "model/model.joblib")
json.dump({"best_model": best_name, "results": results, "features": FEATURES},
          open("model/metrics.json", "w"), indent=2)
print("Tersimpan: model/model.joblib & model/metrics.json")