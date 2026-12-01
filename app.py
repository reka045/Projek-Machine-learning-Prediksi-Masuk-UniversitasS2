import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).parent
app = Flask(__name__)
model = joblib.load(BASE / "model" / "model.joblib")
metrics = json.load(open(BASE / "model" / "metrics.json"))

# (min, max) tiap fitur
RULES = {
    "GRE Score": (260, 340), "TOEFL Score": (0, 120), "University Rating": (1, 5),
    "SOP": (1, 5), "LOR": (1, 5), "CGPA": (0, 10), "Research": (0, 1),
}


def category(p):
    if p >= 80: return "Sangat Tinggi"
    if p >= 65: return "Tinggi"
    if p >= 50: return "Sedang"
    return "Rendah"


@app.get("/")
def index():
    return render_template("index.html", metrics=metrics)


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    row = {}
    for f, (lo, hi) in RULES.items():
        try:
            v = float(data[f])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"Nilai '{f}' tidak valid."), 400
        if not lo <= v <= hi:
            return jsonify(error=f"'{f}' harus antara {lo} dan {hi}."), 400
        row[f] = v
    p = float(model.predict(pd.DataFrame([row])[metrics["features"]])[0])
    p = round(min(max(p, 0), 1) * 100, 1)
    return jsonify(chance=p, category=category(p))


@app.get("/api/metrics")
def get_metrics():
    return jsonify(metrics)


if __name__ == "__main__":
    app.run(debug=True)
