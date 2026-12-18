"""Modelni o'qitib, model.joblib faylga saqlaydi.

Ishga tushirish:  python train_model.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "Data" / "baholar.csv"
MODEL_PATH = PROJECT_ROOT / "Model" / "model.joblib"

FEATURES = ["a1", "a2", "a3", "a4"]
ALL = [f"a{i}" for i in range(1, 16)]
MAX_SCORE = 31  # 14 ta amaliyot x 2 + 5-amaliyot 3 ball

raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
scores = raw[ALL].replace({"-": "0", "": "0"}).astype(float)
X, y = scores[FEATURES], scores[ALL].sum(axis=1)


def new_model():
    return RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, random_state=42
    )


# xato chegarasi: Leave-One-Out xatolarining 80% i shu qiymatdan kichik
loo = np.clip(cross_val_predict(new_model(), X, y, cv=LeaveOneOut()), 0, MAX_SCORE)
margin = float(np.quantile(np.abs(y - loo), 0.8))

model = new_model().fit(X, y)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(
    {"model": model, "features": FEATURES, "max_score": MAX_SCORE, "margin": margin},
    MODEL_PATH,
)
print(f"Saqlandi: {MODEL_PATH} | talabalar: {len(X)} | xato chegarasi: ±{margin:.1f}")
