"""Загрузка отзывов, целевая метка и разбиение по времени."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "reviews.csv"

# Обучаемся на прошлом, порог и модель выбираем на декабре, проверяем на будущем.
VAL_START = pd.Timestamp("2022-12-01")
TEST_START = pd.Timestamp("2022-12-28")

# Просмотры и комментарии накапливаются уже после публикации, а оценки по аспектам
# ставятся вместе с рейтингом и в датасете испорчены: в признаки их брать нельзя.
FORBIDDEN = ["review_views", "review_comments", "Вежливые сотрудники",
             "Доступность и поддержка", "Прозрачные условия", "Удобство приложения, сайта"]


def normalize(text: str) -> str:
    # re, а не Series.str: движок строк pandas 3 (RE2) не считает кириллицу буквами в \W
    return re.sub(r"\W+", " ", text.lower().replace("ё", "е")).strip()


def load(path=RAW) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = pd.DataFrame({
        "id": df["Unnamed: 0"], "bank": df["bank"], "text": df["review"],
        "rating": df["rating_value"], "date": pd.to_datetime(df["review_dttm"]),
    })
    df = df.sort_values(["date", "id"], kind="stable")
    df = df[~pd.Series([normalize(t) for t in df["text"]], index=df.index).duplicated()]
    df["y"] = (df["rating"] <= 2).astype(int)
    return df.reset_index(drop=True)


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "train": df[df["date"] < VAL_START],
        "val": df[(df["date"] >= VAL_START) & (df["date"] < TEST_START)],
        "test": df[df["date"] >= TEST_START],
    }


# Основы названий банков. «Открытие» ловим только рядом со словом «банк» или в кавычках:
# «открытие счета» – обычное слово.
BANK_RE = re.compile(
    r"тиньк\w*|тинек\w*|tinkoff\w*|сбер(?!еж|ега)\w*|sber\w*|\bвтб\w*|\bvtb\w*|альфа[\s-]*банк\w*|альфа\w*|\balfa\w*|"
    r"совком\w*|халв\w*|хоум\w*|home\s?credit|россельхоз\w*|\bрсхб\w*|газпром\w*|\bгпб\b|"
    r"банк\w*\s+[«\"]?открыти\w*|[«\"]открыти\w*[»\"]|\bмтс\b\w*|модуль\s?банк\w*|\bмкб\b|"
    r"московск\w+\s+кредитн\w+|райф+а?й?з\w*|росбанк\w*|уралсиб\w*|почта[\s-]?банк\w*|"
    r"промсвязь\w*|\bпсб\b|ренессанс\w*|русск\w+\s+стандарт\w*|\bубрир\b|\bубрр\b|"
    r"ак\s?барс\w*|юни\s?кредит\w*|ситибанк\w*|\bозон\w*|синар\w*|\bскб\b|зенит\w*|банк\w*\s+[«\"]?абсолют\b",
    re.I)


def mask_banks(text: str) -> str:
    return BANK_RE.sub(" БАНКИМЯ ", text)
