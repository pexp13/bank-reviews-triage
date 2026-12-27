"""Обучает все модели на train, выбирает настройки и порог на val, один раз считает test."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import ROOT, load, split
from triage.metrics import at_threshold, best_threshold, bootstrap_diff, ranking
from triage.models import MODELS

BASE = "TF-IDF слова + логрег"


def run(name, S):
    make, grid = MODELS[name]
    best = None
    for a in grid:
        m = make(a).fit(S["train"], S["train"]["y"])
        p = m.proba(S["val"])
        r = ranking(S["val"]["y"], p)
        if best is None or r["pr_auc"] > best[1]["pr_auc"]:
            best = (a, r, p, m)
    a, r, pv, m = best
    pt = m.proba(S["test"])
    t = best_threshold(S["val"]["y"], pv)
    res = {"alpha": a, "val": r | at_threshold(S["val"]["y"], pv, t),
           "test": ranking(S["test"]["y"], pt) | at_threshold(S["test"]["y"], pt, t)}
    return name, res, m, pv, pt


if __name__ == "__main__":
    S = split(load())
    out = joblib.Parallel(n_jobs=4)(joblib.delayed(run)(n, S) for n in MODELS)
    res = {n: r for n, r, *_ in out}
    P = {n: pt for n, _, _, _, pt in out}
    y = S["test"]["y"]
    winner = max(res, key=lambda n: res[n]["val"]["pr_auc"])
    for n in res:
        if n != BASE:
            res[n]["test_auc_minus_base"] = bootstrap_diff(y, P[n], P[BASE])
    meta = {k: {"n": len(v), "neg_share": float(v["y"].mean()), "from": str(v["date"].min().date()),
                "to": str(v["date"].max().date())} for k, v in S.items()}
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps({"split": meta, "winner_by_val": winner, "models": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    joblib.dump({n: (m.est, pv, pt) for n, _, m, pv, pt in out if n in (winner, BASE)}, ROOT / "cache" / "models.joblib")
    print(json.dumps(meta, ensure_ascii=False), "\nвыбрана на val:", winner)
    for n, r in sorted(res.items(), key=lambda x: -x[1]["val"]["pr_auc"]):
        v, t = r["val"], r["test"]
        d = r.get("test_auc_minus_base", {})
        print(f"{n:40} a={r['alpha']} val PR {v['pr_auc']:.3f} ROC {v['roc_auc']:.3f} | test PR {t['pr_auc']:.3f} "
              f"ROC {t['roc_auc']:.3f} P {t['precision']:.3f} R {t['recall']:.3f} F1 {t['f1']:.3f} цена {t['cost']}/{t['cost_read_all']} "
              + (f"Δ {d['diff']:+.3f} [{d['lo']:+.3f}; {d['hi']:+.3f}]" if d else ""))
