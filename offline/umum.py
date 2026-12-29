"""Konstanta dan fungsi yang dipakai semua skrip offline."""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.nlp_utils import ID2LABEL, LABEL_MAP, Preprocessor, clean_text, text_hash  # noqa: E402,F401

SEED = 42
KELAS = ["negatif", "netral", "positif"]
TFIDF = dict(ngram_range=(1, 2), max_df=0.95, sublinear_tf=True,
             lowercase=False, token_pattern=r"(?u)\b\w+\b")


def muat_data():
    return pd.read_csv(ROOT / "data" / "dataset_split.csv", keep_default_na=False)


def buat_vectorizer(min_df):
    return TfidfVectorizer(min_df=min_df, **TFIDF)


def buat_model(nama, C):
    if nama == "LogReg":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED)
    return LinearSVC(C=C, class_weight="balanced", random_state=SEED, max_iter=20000)


def simpan_json(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
