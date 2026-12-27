"""Скачивает датасет в data/ (в git он не хранится: лицензия не указана)."""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import RAW

URL = "https://huggingface.co/datasets/Romjiik/Russian_bank_reviews/resolve/main/final_review_dataset_extended.csv"
RAW.parent.mkdir(exist_ok=True)
urllib.request.urlretrieve(URL, RAW)
print(RAW, RAW.stat().st_size, "байт")
