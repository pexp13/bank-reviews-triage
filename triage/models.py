"""Модели. У каждой fit(df, y) и proba(df) -> вероятность негативного отзыва."""
import re

import numpy as np
from catboost import CatBoostClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import ROOT, mask_banks

MEMORY = str(ROOT / "cache" / "sklearn")  # TF-IDF не пересчитывается для каждого alpha


class Model:
    """select – что взять из таблицы, est – оценщик sklearn."""

    def __init__(self, select, est):
        self.select, self.est = select, est

    def fit(self, df, y):
        self.est.fit(self.select(df), y)
        return self

    def proba(self, df):
        return self.est.predict_proba(self.select(df))[:, 1]


def texts(df):
    return df["text"].tolist()


def masked_texts(df):
    return [mask_banks(t) for t in df["text"]]


def words():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)


def chars():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=200_000)


def logreg(alpha):
    return LogisticRegression(alpha=alpha, max_iter=2000)


SURFACE = ["слов", "восклицательных", "вопросительных", "доля заглавных", "чисел", "абзацев"]


def surface(texts_):
    """Простые признаки формы текста."""
    rows = []
    for t in texts_:
        letters = [c for c in t if c.isalpha()]
        rows.append([len(t.split()), t.count("!"), t.count("?"),
                     sum(c.isupper() for c in letters) / max(len(letters), 1),
                     len(re.findall(r"\d+", t)), t.count("\n") + 1])
    return np.array(rows, dtype=float)


class SvdCatBoost:
    """CatBoost не любит десятки тысяч разреженных столбцов, поэтому TF-IDF сжимаем через SVD."""

    def fit(self, X, y):
        self.vec = make_pipeline(words(), TruncatedSVD(150, random_state=0))
        F = np.hstack([self.vec.fit_transform(X), surface(X)])
        self.cb = CatBoostClassifier(iterations=500, depth=5, learning_rate=0.06, random_seed=0,
                                     thread_count=2, verbose=0, allow_writing_files=False).fit(F, y)
        return self

    def predict_proba(self, X):
        return self.cb.predict_proba(np.hstack([self.vec.transform(X), surface(X)]))


def embeddings(name):
    def select(df):
        z = np.load(ROOT / "cache" / f"emb_{name}.npz")
        pos = {int(i): k for k, i in enumerate(z["ids"])}
        return z["vecs"][[pos[int(i)] for i in df["id"]]]
    return select


ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.2, 1.0)

# имя -> (функция от силы регуляризации, список значений для перебора на валидации)
MODELS = {
    "Заглушка": (lambda a: Model(texts, DummyClassifier()), [None]),
    "Только банк": (lambda a: Model(lambda d: d[["bank"]], make_pipeline(
        OneHotEncoder(handle_unknown="ignore"), logreg(a))), [1.0]),
    "Только форма текста": (lambda a: Model(lambda d: surface(texts(d)), make_pipeline(
        StandardScaler(), logreg(a))), [1.0]),
    "TF-IDF слова + логрег": (lambda a: Model(texts, make_pipeline(words(), logreg(a), memory=MEMORY)), ALPHAS),
    "TF-IDF слова и символы + логрег": (lambda a: Model(texts, make_pipeline(
        make_union(words(), chars()), logreg(a), memory=MEMORY)), ALPHAS),
    "То же, названия банков скрыты": (lambda a: Model(masked_texts, make_pipeline(
        make_union(words(), chars()), logreg(a), memory=MEMORY)), ALPHAS),
    "TF-IDF + SVD + CatBoost": (lambda a: Model(texts, SvdCatBoost()), [None]),
    "Эмбеддинги rubert-tiny2 + логрег": (lambda a: Model(embeddings("rubert-tiny2"), make_pipeline(
        StandardScaler(), logreg(a))), (1.0, 10.0, 100.0, 1000.0)),
    "Эмбеддинги rubert-mini-frida + логрег": (lambda a: Model(embeddings("rubert-mini-frida"), make_pipeline(
        StandardScaler(), logreg(a))), (1.0, 10.0, 100.0, 1000.0)),
}
