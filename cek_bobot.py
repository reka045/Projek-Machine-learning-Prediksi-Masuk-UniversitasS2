import json, joblib, pandas as pd

model = joblib.load("model/model.joblib")
fitur = json.load(open("model/metrics.json"))["features"]
bobot = model.named_steps["model"].coef_
print(pd.Series(bobot, index=fitur).sort_values(ascending=False).round(4))