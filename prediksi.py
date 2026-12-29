"""Satu prediksi dari terminal, tanpa pelatihan ulang: python prediksi.py "teks ulasan" [versi]"""
import json
import sys

from src.inferensi import Prediktor, daftar_versi

teks = sys.argv[1] if len(sys.argv) > 1 else ""
versi = sys.argv[2] if len(sys.argv) > 2 else daftar_versi()[0]
print(json.dumps(Prediktor(versi).prediksi(teks), ensure_ascii=False, indent=2))
