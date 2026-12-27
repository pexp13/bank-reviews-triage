"""Сравнивает предсказания дообученной модели из Colab с выбранной моделью.

python scripts/compare_finetuned.py finetuned_predictions.csv   # столбцы id, split, p
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import ROOT, load, split
from triage.metrics import at_threshold, best_threshold, bootstrap_diff, ranking

S = split(load())
P = pd.read_csv(sys.argv[1])
p = {}
for k in ("val", "test"):
    s = P[P["split"] == k].set_index("id")["p"]
    assert s.index.is_unique and set(s.index) == set(S[k]["id"]), f"{k}: набор отзывов не совпадает с нашим разбиением"
    p[k] = s.loc[S[k]["id"]].to_numpy()
name = json.loads((ROOT / "reports/metrics.json").read_text(encoding="utf-8"))["winner_by_val"]
base = joblib.load(ROOT / "cache/models.joblib")[name][2]
t = best_threshold(S["val"]["y"], p["val"])
y = S["test"]["y"]
res = {"val": ranking(S["val"]["y"], p["val"]), "test": ranking(y, p["test"]) | at_threshold(y, p["test"], t),
       "base": name, "test_auc_minus_base": bootstrap_diff(y, p["test"], base)}
(ROOT / "reports/finetuned.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
