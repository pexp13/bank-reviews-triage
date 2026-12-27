import numpy as np
import pandas as pd

from triage.data import TEST_START, VAL_START, mask_banks, normalize, split
from triage.metrics import best_threshold, bootstrap_diff, cost


def test_normalize_keeps_cyrillic():
    assert normalize("Ёлки,  ПАЛКИ!") == "елки палки"


def test_split_is_ordered_and_complete():
    d = pd.DataFrame({"date": pd.date_range("2022-11-25", "2023-01-05")})
    s = split(d)
    assert s["train"].date.max() < VAL_START <= s["val"].date.min()
    assert s["val"].date.max() < TEST_START <= s["test"].date.min()
    assert sum(map(len, s.values())) == len(d)


def test_mask_banks():
    out = mask_banks("Тинькофф лучше, чем Сбербанк, ВТБ и банк «Открытие»")
    assert out.count("БАНКИМЯ") == 4
    assert mask_banks("открытие счета в отделении") == "открытие счета в отделении"
    assert mask_banks("абсолютно все сбережения") == "абсолютно все сбережения"


def test_cost_and_threshold():
    y, p = np.array([1, 1, 0, 0]), np.array([.9, .4, .5, .1])
    assert cost(y, p >= .45) == 6
    assert cost(y, p >= best_threshold(y, p)) == 1  # дешевле прочитать лишний, чем пропустить жалобу


def test_bootstrap_same_model_is_zero():
    y, p = np.array([0, 1] * 20), np.random.default_rng(0).random(40)
    r = bootstrap_diff(y, p, p, n=50)
    assert r == {"diff": 0, "lo": 0, "hi": 0}
