"""Сводка ручной разметки ошибок и проверка другого определения жалобы (оценки 1-3).

python scripts/error_causes.py [finetuned_predictions.csv]
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import ROOT, load, split
from triage.metrics import at_threshold, best_threshold
from triage.models import MODELS

lab = pd.read_csv(ROOT / "reports/error_labels.csv")
S = split(load())
L = ["Причины ошибок (один разметчик)", pd.crosstab(lab["причина"], lab["тип"]).to_string(), "",
     "Лишние: причина по оценке автора",
     pd.crosstab(lab[lab["тип"] == "лишний"]["причина"], lab[lab["тип"] == "лишний"]["оценка"]).to_string()]

name = "TF-IDF слова + логрег"
_, pv, pt = joblib.load(ROOT / "cache/models.joblib")[name]
P = {"та же модель": (pv, pt)}
make, grid = MODELS[name]
y3 = {k: (d["rating"] <= 3).astype(int) for k, d in S.items()}
fits = [make(a).fit(S["train"], y3["train"]) for a in grid]
best = max(fits, key=lambda m: average_precision_score(y3["val"], m.proba(S["val"])))
P["обучена на 1-3"] = (best.proba(S["val"]), best.proba(S["test"]))
L += ["", f"Если жалоба = оценки 1-3 (в test {y3['test'].mean():.1%})"]
for k, (v, t) in P.items():
    m = at_threshold(y3["test"], t, best_threshold(y3["val"], v))
    L.append(f"  {k}: ROC-AUC val {roc_auc_score(y3['val'], v):.3f}, test {roc_auc_score(y3['test'], t):.3f}; "
             f"точность {m['precision']:.3f}, полнота {m['recall']:.3f}, цена {m['cost']} / читать все {m['cost_read_all']}")

if len(sys.argv) > 1:
    f = pd.read_csv(sys.argv[1])
    f = {k: f[f["split"] == k].set_index("id")["p"].loc[S[k]["id"]] for k in ("val", "test")}
    t = best_threshold(S["val"]["y"], f["val"].to_numpy())
    lab["ruBERT отобрал"] = lab["id"].map(f["test"]) >= t
    L += ["", "ruBERT на тех же ошибках: сколько отобрал в очередь",
          lab.groupby(["тип", "причина"])["ruBERT отобрал"].agg(["sum", "size"]).to_string()]
rep = "\n".join(L)
print(rep)
(ROOT / "reports/error_causes.txt").write_text(rep + "\n", encoding="utf-8")
