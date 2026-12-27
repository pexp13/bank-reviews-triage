"""Разбор выбранной модели: сдвиг, банки, оценки 3–4, слова, ошибки, графики."""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import ROOT, load, split
from triage.metrics import cost

M = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
name = M["winner_by_val"]
S = split(load())
est, pv, pt = joblib.load(ROOT / "cache" / "models.joblib")[name]
t = M["models"][name]["test"]["threshold"]
va, te = S["val"].assign(p=pv), S["test"].assign(p=pt)
te["flag"] = te["p"] >= t
L = [f"Модель: {name}, порог {t:.3f}", ""]


def auc(d):
    return roc_auc_score(d["y"], d["p"]) if d["y"].nunique() == 2 else float("nan")


L.append("Откуда падение ROC-AUC (val -> test)")
for lab, d in (("val", va), ("test", te)):
    ex = d[~d["rating"].isin([3, 4])]
    L.append(f"  {lab:4}: все {auc(d):.3f}; без оценок 3-4 {auc(ex):.3f}; "
             f"доля 3-4 среди не-негатива {d[d.y == 0]['rating'].isin([3, 4]).mean():.2f}")
L += ["", "Test по оценкам: отзывов, средняя вероятность негатива, доля отобранных"]
for r, d in te.groupby("rating"):
    L.append(f"  {r}: {len(d):5} {d['p'].mean():.2f} {d['flag'].mean():.2f}")
L += ["", "Test по времени: отзывов, доля негатива, ROC-AUC, полнота, точность"]
per = np.where(te["date"] < "2023-02-01", "до февраля 2023", "февраль-декабрь 2023")
for k, d in te.groupby(per):
    L.append(f"  {k:22} {len(d):5} {d['y'].mean():.2f} {auc(d):.3f} "
             f"{d[d.y == 1]['flag'].mean():.3f} {d[d.flag]['y'].mean():.3f}")
L += ["", "Test по банкам (не меньше 80 отзывов): отзывов, доля негатива, ROC-AUC внутри банка"]
for b, d in sorted(te.groupby("bank"), key=lambda x: -len(x[1])):
    if len(d) >= 80:
        L.append(f"  {b:34} {len(d):5} {d['y'].mean():.2f} {auc(d):.3f}")
L += ["", "Калибровка на test: средняя вероятность -> доля негатива"]
for _, d in te.groupby(pd.cut(te["p"], [0, .1, .3, .5, .7, .9, 1], include_lowest=True), observed=True):
    L.append(f"  {d['p'].mean():.2f} -> {d['y'].mean():.2f}  (n={len(d)})")
miss, extra = te[(te.y == 1) & ~te.flag], te[(te.y == 0) & te.flag]
L += ["", f"Ошибки: пропущено жалоб {len(miss)}, лишних отзывов {len(extra)} "
      f"(из них с оценкой 3-4: {extra['rating'].isin([3, 4]).sum()}, с 5: {(extra['rating'] == 5).sum()})",
      f"Отобрано {te.flag.mean():.1%} отзывов, полнота {te[te.y == 1].flag.mean():.1%}",
      f"Цена: модель {cost(te.y, te.flag)}, читать все {cost(te.y, np.ones(len(te), bool))}, "
      f"порог 0.5 {cost(te.y, te.p >= .5)}"]
if hasattr(est, "steps") and hasattr(est[-1], "coef_"):
    f, w = est[0].get_feature_names_out(), est[-1].coef_[0]
    o = np.argsort(w)
    L += ["", "Слова за жалобу: " + ", ".join(f[o[::-1][:25]]), "Слова против: " + ", ".join(f[o[:25]])]
rep = "\n".join(L)
print(rep)
(ROOT / "reports" / "analysis.txt").write_text(rep + "\n", encoding="utf-8")

# Ошибки с текстами – только локально, для ручного разбора
priv = ROOT / "reports" / "private"
priv.mkdir(exist_ok=True)
pd.concat([miss.sort_values("p").head(40).assign(тип="пропуск"),
           extra.sort_values("p", ascending=False).head(40).assign(тип="лишний")]
          ).assign(причина="")[["id", "тип", "причина", "rating", "p", "bank", "date", "text"]
                               ].to_csv(priv / "errors.csv", index=False, encoding="utf-8-sig")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.5, 3.8))
order = sorted(M["models"], key=lambda n: M["models"][n]["test"]["roc_auc"])
v = [M["models"][n]["test"]["roc_auc"] for n in order]
ax.barh(order, v, color=["#2563a8" if n == name else "#b9c4d0" for n in order])
for i, x in enumerate(v):
    ax.text(x + .005, i, f"{x:.3f}".replace(".", ","), va="center")
ax.set(xlim=(.4, 1), xlabel="ROC-AUC на новых отзывах (ось от 0,4)", title="Синяя – модель, выбранная на валидации")
fig.tight_layout(); fig.savefig(ROOT / "reports/figures/models.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.8))
pr, rc, _ = precision_recall_curve(te.y, te.p)
ax.plot(rc, pr, color="#2563a8", lw=2)
ax.plot(te[te.y == 1].flag.mean(), te[te.flag].y.mean(), "o", color="#c2410c")
ax.annotate("выбранный порог", (te[te.y == 1].flag.mean(), te[te.flag].y.mean()), (-110, -22), textcoords="offset points")
ax.axhline(te.y.mean(), color="#999", ls="--", lw=1); ax.text(.02, te.y.mean() + .008, "читать все подряд", color="#666")
ax.set(xlabel="Полнота", ylabel="Точность", ylim=(.6, 1.02), title="Жалобы на новых отзывах")
fig.tight_layout(); fig.savefig(ROOT / "reports/figures/pr.png", dpi=160)
