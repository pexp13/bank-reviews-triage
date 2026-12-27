"""Метрики, выбор порога по цене ошибки и бутстреп."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

COST_MISS = 5   # пропущенная жалоба
COST_EXTRA = 1  # зря прочитанный отзыв


def cost(y, flagged) -> int:
    y, flagged = np.asarray(y), np.asarray(flagged)
    return int(COST_MISS * ((y == 1) & ~flagged).sum() + COST_EXTRA * ((y == 0) & flagged).sum())


def best_threshold(y, p) -> float:
    """Порог с минимальной суммарной ценой ошибок; отзыв отбирается при p >= порога."""
    grid = np.unique(np.concatenate([[0.0], np.asarray(p), [1.0 + 1e-9]]))
    if len(grid) > 1000:
        grid = np.quantile(grid, np.linspace(0, 1, 1000))
    return float(grid[int(np.argmin([cost(y, p >= t) for t in grid]))])


def ranking(y, p) -> dict:
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def at_threshold(y, p, t) -> dict:
    f = np.asarray(p) >= t
    return {"threshold": float(t), "precision": float(precision_score(y, f, zero_division=0)),
            "recall": float(recall_score(y, f)), "f1": float(f1_score(y, f)),
            "flagged_share": float(f.mean()), "cost": cost(y, f),
            "cost_read_all": cost(y, np.ones(len(f), bool))}


def bootstrap_diff(y, a, b, metric=roc_auc_score, n=1000, seed=0) -> dict:
    """Парный бутстреп разницы metric(a) - metric(b), 95% интервал."""
    y, a, b = map(np.asarray, (y, a, b))
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            out.append(metric(y[i], a[i]) - metric(y[i], b[i]))
    lo, hi = np.quantile(out, [0.025, 0.975])
    return {"diff": float(metric(y, a) - metric(y, b)), "lo": float(lo), "hi": float(hi)}
