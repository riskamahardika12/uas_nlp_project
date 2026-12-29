"""
inferensi.py - tahap online: memuat artefak, memvalidasi input, memprediksi,
dan mencatat log anonim. Tidak ada fit() di berkas ini.
"""
import csv
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from .nlp_utils import EMOJI_NEGATIF, EMOJI_POSITIF, Preprocessor, mask_privacy

ROOT = Path(__file__).resolve().parents[1]
MAKS_KARAKTER = 1000
KOLOM_LOG = ["id_log", "waktu", "versi_model", "jumlah_kata", "status", "prediksi", "keyakinan",
             "fitur_dikenal", "waktu_respons_ms", "umpan_balik", "label_koreksi", "teks_disamarkan"]


def daftar_versi():
    return sorted((p.name for p in (ROOT / "models").iterdir() if (p / "model.joblib").exists()), reverse=True)


def validasi(teks):
    """Kembalikan pesan kesalahan, atau None jika input layak diproses."""
    if teks is None or not str(teks).strip():
        return "Input kosong. Tulis satu ulasan terlebih dahulu."
    if len(teks) > MAKS_KARAKTER:
        return f"Ulasan terlalu panjang (maksimal {MAKS_KARAKTER} karakter)."
    ada_emoji = any(c in EMOJI_POSITIF | EMOJI_NEGATIF for c in teks)
    if not ada_emoji and not re.search(r"[^\W\d_]{2,}", teks):
        return "Input tidak memuat kata. Tulis ulasan dengan huruf, bukan hanya angka atau simbol."
    return None


class Prediktor:
    def __init__(self, versi):
        d = ROOT / "models" / versi
        self.config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.label = {int(k): v for k, v in
                      json.loads((d / "label_map.json").read_text(encoding="utf-8")).items()}
        self.vec = joblib.load(d / "tfidf.joblib")
        self.model = joblib.load(d / "model.joblib")
        self.prep = Preprocessor(**self.config["preprocessing"])
        self.versi = versi

    def prediksi(self, teks):
        mulai = time.perf_counter()
        pesan = validasi(teks)
        dasar = dict(id_log=uuid.uuid4().hex[:10], versi_model=self.versi,
                     jumlah_kata=len(str(teks or "").split()))
        if pesan:
            return {**dasar, "status": "ditolak", "pesan": pesan, "waktu_respons_ms": self._ms(mulai)}
        bersih = self.prep(teks)
        x = self.vec.transform([bersih])
        prob = self.model.predict_proba(x)[0]
        i = int(prob.argmax())
        if x.nnz == 0:
            status, pesan = "tidak_dikenal", "Tidak ada kata yang dikenal model, jadi sentimen belum dapat dinilai."
        elif prob[i] < self.config["ambang_yakin"]:
            status, pesan = "kurang_yakin", "Model kurang yakin. Sebaiknya diperiksa manual."
        else:
            status, pesan = "ok", ""
        nama = self.vec.get_feature_names_out()
        andil = x.toarray()[0] * self.model.coef_[i]
        atas = [(nama[j], round(float(andil[j]), 3)) for j in np.argsort(-andil)[:5] if andil[j] > 0]
        return {**dasar, "status": status, "pesan": pesan, "teks_bersih": bersih,
                "prediksi": self.label[i] if status != "tidak_dikenal" else "", "keyakinan": round(float(prob[i]), 3),
                "probabilitas": {self.label[k]: round(float(v), 3) for k, v in enumerate(prob)},
                "fitur_dikenal": int(x.nnz), "fitur_berpengaruh": atas, "waktu_respons_ms": self._ms(mulai)}

    @staticmethod
    def _ms(mulai):
        return round((time.perf_counter() - mulai) * 1000, 2)


def catat_log(hasil, umpan_balik="", label_koreksi="", teks=None, path=None):
    """
    Log anonim: tanpa nama, akun, atau alamat IP. Teks hanya disimpan bila
    pengguna mengizinkan (teks diisi), dan selalu disamarkan lebih dulu.
    """
    path = Path(path or ROOT / "logs" / "log_aplikasi.csv")
    baru = not path.exists()
    baris = {k: hasil.get(k, "") for k in KOLOM_LOG}
    baris.update(waktu=datetime.now().isoformat(timespec="seconds"), umpan_balik=umpan_balik,
                 label_koreksi=label_koreksi, teks_disamarkan=mask_privacy(teks) if teks else "")
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KOLOM_LOG)
        if baru:
            w.writeheader()
        w.writerow(baris)
