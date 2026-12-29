"""
Tahap offline 1: pilih konfigurasi TANPA menyentuh data test.

Validasi silang bergrup 5-fold, diulang dengan 3 seed, pada train+validation.
TF-IDF di-fit ulang hanya pada bagian latih di setiap fold. Grup = hash teks
bersih, sehingga ulasan yang sama tidak pernah ada di dua sisi fold.
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from umum import ROOT, SEED, Preprocessor, buat_model, buat_vectorizer, muat_data, simpan_json, text_hash

VARIAN = {
    "A. UTS": {},
    "B. UTS tanpa 'dana'": dict(hapus_dana=True),
    "C. + kamus": dict(kamus_tambahan=True),
    "D. + stopword dulu": dict(stopword_dulu=True),
    "E. + emoji": dict(emoji_token=True),
    "F. C+D+E": dict(kamus_tambahan=True, stopword_dulu=True, emoji_token=True),
    "G. C+D+E tanpa 'dana'": dict(kamus_tambahan=True, stopword_dulu=True, emoji_token=True, hapus_dana=True),
}
GRID_C = {"LogReg": [0.3, 1, 3, 10], "LinearSVC": [0.03, 0.1, 0.3, 1]}
GRID_MIN_DF = [1, 2]

df = muat_data()
dev = df[df.split != "test"].reset_index(drop=True)
y = dev.label_id.to_numpy()
grup = dev.text_raw.map(Preprocessor(**VARIAN["F. C+D+E"])).map(text_hash).to_numpy()
lipatan = [tv for s in (SEED, SEED + 1, SEED + 2)
           for tv in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(dev, y, grup)]
assert all(not set(grup[a]) & set(grup[b]) for a, b in lipatan)

baris = []
skor0 = [f1_score(y[b], DummyClassifier(strategy="most_frequent").fit(y[a], y[a]).predict(y[b]),
                  average="macro") for a, b in lipatan]
baris.append(dict(varian="-", model="Kelas terbanyak", C=np.nan, min_df=np.nan,
                  macro_f1=np.mean(skor0), std=np.std(skor0)))
for nama_v, opsi in VARIAN.items():
    teks = dev.text_raw.map(Preprocessor(**opsi)).to_numpy()
    for min_df in GRID_MIN_DF:
        fitur = []
        for a, b in lipatan:
            v = buat_vectorizer(min_df)
            fitur.append((v.fit_transform(teks[a]), v.transform(teks[b])))
        for model, daftar_c in GRID_C.items():
            for C in daftar_c:
                s = [f1_score(y[b], buat_model(model, C).fit(Xa, y[a]).predict(Xb), average="macro")
                     for (a, b), (Xa, Xb) in zip(lipatan, fitur)]
                baris.append(dict(varian=nama_v, model=model, C=C, min_df=min_df,
                                  macro_f1=np.mean(s), std=np.std(s)))

hasil = pd.DataFrame(baris).sort_values("macro_f1", ascending=False)
hasil.round(4).to_csv(ROOT / "results" / "eksperimen_cv.csv", index=False)
terbaik = hasil[hasil.model != "Kelas terbanyak"].groupby(["varian", "model"], sort=False).head(1)
tabel = terbaik.pivot(index="varian", columns="model", values="macro_f1").round(3)
tabel.to_csv(ROOT / "results" / "ringkasan_varian.csv")
print(tabel, "\n")
print(hasil.head(8).round(4).to_string(index=False))
print(hasil[hasil.model == "Kelas terbanyak"].round(4).to_string(index=False))

pilih = {m: hasil[hasil.model == m].iloc[0] for m in GRID_C}
simpan_json({m: dict(varian=r.varian, opsi=VARIAN[r.varian], C=float(r.C), min_df=int(r.min_df),
                     cv_macro_f1=round(float(r.macro_f1), 4), cv_std=round(float(r["std"]), 4))
             for m, r in pilih.items()}, ROOT / "results" / "konfigurasi_terpilih.json")
