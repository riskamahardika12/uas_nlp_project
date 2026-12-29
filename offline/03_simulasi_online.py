"""
Menjalankan input simulasi lewat modul online v1 dan menulis log anonim.
Input di data/input_simulasi.csv DITULIS UNTUK PENGUJIAN, bukan ulasan asli,
jadi teksnya boleh ditampilkan di log. Label koreksi = label yang dimaksud penulis.
"""
import pandas as pd

from umum import ROOT
from src.inferensi import Prediktor, catat_log

LOG = ROOT / "logs" / "log_demo.csv"
LOG.unlink(missing_ok=True)
m = Prediktor("v1")
m.prediksi("pemanasan")  # panggilan pertama tidak dihitung
d = pd.read_csv(ROOT / "data" / "input_simulasi.csv")
for r in d[d.kelompok == "umpan_balik"].itertuples():
    h = m.prediksi(r.teks)
    catat_log(h, "benar" if h["prediksi"] == r.label else "koreksi", r.label, r.teks, LOG)
for teks in ("", "12345 !!!", "monyet"):
    catat_log(m.prediksi(teks), path=LOG)
log = pd.read_csv(LOG)
print(log[["status", "prediksi", "umpan_balik"]].value_counts(dropna=False))
