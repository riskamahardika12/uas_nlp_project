"""
Bukti hasil evaluasi: Regresi Logistik vs LinearSVC.
Jalankan: python bukti_evaluasi.py

Semua angka dihitung langsung dari data/dataset_split.csv, bukan dibaca
dari berkas hasil. Bandingkan dengan Tabel 3, 4, dan 5 pada laporan.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "offline"))
from umum import KELAS, Preprocessor, buat_model, buat_vectorizer, muat_data, text_hash  # noqa: E402


def judul(teks):
    print("\n" + "=" * 64 + f"\n{teks}\n" + "=" * 64)


# 1. Data dan pembagian dari UTS
df = muat_data()
train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
judul("1. DATA")
print(df.groupby(["split", "label"]).size().unstack()[KELAS].loc[["train", "val", "test"]])

# 2. Konfigurasi terbaik tiap model (hasil offline/01_eksperimen.py)
konfig = json.loads((ROOT / "results/konfigurasi_terpilih.json").read_text(encoding="utf-8"))
judul("2. KONFIGURASI")
for nama, k in konfig.items():
    print(f"{nama:10s} C={k['C']}, min_df={k['min_df']}, preprocessing: {k['varian']}")

# 3. Validasi silang bergrup 5-fold x 3 seed pada train+validation
judul("3. VALIDASI SILANG (macro-F1 rata-rata dari 15 fold)")
dev = df[df.split != "test"].reset_index(drop=True)
y = dev.label_id.to_numpy()
prep_grup = Preprocessor(kamus_tambahan=True, stopword_dulu=True, emoji_token=True)
grup = dev.text_raw.map(prep_grup).map(text_hash).to_numpy()
fold = [f for s in (42, 43, 44) for f in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(dev, y, grup)]
for nama, k in konfig.items():
    teks = dev.text_raw.map(Preprocessor(**k["opsi"])).to_numpy()
    skor = []
    for a, b in fold:
        vec = buat_vectorizer(k["min_df"])                 # TF-IDF di-fit hanya pada bagian latih
        model = buat_model(nama, k["C"]).fit(vec.fit_transform(teks[a]), y[a])
        skor.append(f1_score(y[b], model.predict(vec.transform(teks[b])), average="macro"))
    print(f"{nama:10s} {np.mean(skor):.3f} (simpangan {np.std(skor):.3f})")

# 4. Latih pada train, bandingkan pada validation
judul("4. VALIDATION (74 ulasan)")
jadi = {}
for nama, k in konfig.items():
    prep, vec = Preprocessor(**k["opsi"]), buat_vectorizer(k["min_df"])
    model = buat_model(nama, k["C"]).fit(vec.fit_transform(train.text_raw.map(prep)), train.label_id)
    jadi[nama] = (prep, vec, model)
    p = model.predict(vec.transform(val.text_raw.map(prep)))
    f1 = f1_score(val.label_id, p, average=None)
    print(f"{nama:10s} macro-F1={f1.mean():.3f}  akurasi={accuracy_score(val.label_id, p):.3f}  "
          + "  ".join(f"F1 {c}={v:.3f}" for c, v in zip(KELAS, f1)))

# 5. Hanya model terpilih yang diuji pada test
terpilih = max(konfig, key=lambda m: konfig[m]["cv_macro_f1"])
prep, vec, model = jadi[terpilih]
p = model.predict(vec.transform(test.text_raw.map(prep)))
judul(f"5. TEST (72 ulasan), model terpilih: {terpilih} v1")
print(classification_report(test.label_id, p, target_names=KELAS, digits=3))
print("Confusion matrix (baris = asli, kolom = prediksi):")
print(" " * 10 + "".join(f"{c:>10s}" for c in KELAS))
for c, baris in zip(KELAS, confusion_matrix(test.label_id, p)):
    print(f"{c:10s}" + "".join(f"{n:10d}" for n in baris))
dasar = DummyClassifier(strategy="most_frequent").fit(train[["label_id"]], train.label_id).predict(test[["label_id"]])
print(f"\nPembanding, tebakan kelas terbanyak: macro-F1={f1_score(test.label_id, dasar, average='macro'):.3f}")
