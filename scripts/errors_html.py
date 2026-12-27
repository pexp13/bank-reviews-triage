"""Страница для ручного разбора ошибок: reports/private/errors.html (в git не попадает).

Слова подсвечены по вкладу в решение модели: красные – за жалобу, зеленые – против.
"""
import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import ROOT

meta = json.loads((ROOT / "reports/metrics.json").read_text(encoding="utf-8"))
est = joblib.load(ROOT / "cache/models.joblib")[meta["winner_by_val"]][0]
vec, coef = est[0], est[-1].coef_[0]
vocab = vec.vocabulary_
df = pd.read_csv(ROOT / "reports/private/errors.csv")
X = vec.transform(df["text"])


def pieces(text, row):
    """Текст кусками [строка, вклад]; вклад пары слов делится между ними поровну."""
    val = dict(zip(row.indices, row.data * coef[row.indices]))
    ms = list(re.finditer(r"(?u)\b\w\w+\b", text))
    toks = [m.group().lower() for m in ms]
    score = [val.get(vocab.get(t), 0.0) for t in toks]
    for i in range(len(toks) - 1):
        c = val.get(vocab.get(f"{toks[i]} {toks[i + 1]}"), 0.0) / 2
        score[i] += c
        score[i + 1] += c
    out, pos = [], 0
    for m, s in zip(ms, score):
        out += [[text[pos:m.start()], 0], [m.group(), round(float(s), 3)]]
        pos = m.end()
    return out + [[text[pos:], 0]]


rows = [{"id": int(r.id), "type": r.тип, "rating": int(r.rating), "p": round(float(r.p), 3), "bank": r.bank,
         "date": str(r.date)[:10], "text": pieces(r.text, X[i])} for i, r in enumerate(df.itertuples())]
data = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
page = (Path(__file__).parent / "errors_template.html").read_text(encoding="utf-8").replace("/*DATA*/[]", data)
out = ROOT / "reports/private/errors.html"
out.write_text(page, encoding="utf-8")
print(out, len(rows))
