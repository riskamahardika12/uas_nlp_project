"""
Tahap offline 3: satu siklus umpan balik -> model v2.

Data latih = train UTS + koreksi dari log. Kandidat (kamus tambahan, bobot
umpan balik) dipilih dengan macro-F1 VALIDATION. Set "cek_akhir" dan test
hanya dipakai untuk melaporkan sebelum-sesudah.
"""
import importlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from umum import KELAS, ID2LABEL, LABEL_MAP, ROOT, Preprocessor, buat_model, buat_vectorizer, muat_data
from src.inferensi import Prediktor

latih = importlib.import_module("02_latih_evaluasi")
KAMUS_EKSTRA = {"ngelag": "lambat", "gampang": "mudah", "recommended": "rekomendasi",
                "markotop": "mantap", "nyimpen": "simpan"}

cfg = json.loads((ROOT / "models/v1/config.json").read_text(encoding="utf-8"))
df = muat_data()
tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
log = pd.read_csv(ROOT / "logs/log_demo.csv")
fb = log[log.label_koreksi.notna()][["teks_disamarkan", "label_koreksi"]]
fb.columns = ["teks", "label"]
fb.to_csv(ROOT / "data/umpan_balik_latih.csv", index=False)
sim = pd.read_csv(ROOT / "data/input_simulasi.csv")
cek = sim[sim.kelompok == "cek_akhir"]
teks = pd.concat([tr.text_raw, fb.teks], ignore_index=True)
y = np.r_[tr.label_id, fb.label.map(LABEL_MAP)]


def latih_kandidat(kamus, bobot):
    prep = Preprocessor(**{**cfg["preprocessing"], "kamus_ekstra": kamus})
    vec = buat_vectorizer(cfg["tfidf"]["min_df"])
    X = vec.fit_transform(teks.map(prep))
    w = np.r_[np.ones(len(tr)), np.full(len(fb), bobot)]
    return prep, vec, buat_model(cfg["model"], cfg["C"]).fit(X, y, sample_weight=w)


def f1(k, t, yy):
    prep, vec, mdl = k
    return f1_score(yy, mdl.predict(vec.transform(t.map(prep))), average="macro")


v0 = Prediktor("v1")
lama = (v0.prep, v0.vec, v0.model)
baris, kandidat = [dict(kandidat="v1", kamus=False, bobot=0, val_macro_f1=f1(lama, va.text_raw, va.label_id))], {}
for nama, kamus in (("data", {}), ("data+kamus", KAMUS_EKSTRA)):
    for bobot in (1, 2, 3, 5):
        k = kandidat[(nama, bobot)] = latih_kandidat(kamus, bobot)
        baris.append(dict(kandidat=nama, kamus=bool(kamus), bobot=bobot, val_macro_f1=f1(k, va.text_raw, va.label_id)))
tab = pd.DataFrame(baris).round(4)
tab.to_csv(ROOT / "results/perbaikan_kandidat.csv", index=False)
print(tab.to_string(index=False))
b = tab.iloc[1:].sort_values(["val_macro_f1", "bobot"], ascending=[False, True], kind="stable").iloc[0]
baru = kandidat[(b.kandidat, b.bobot)]
latih.simpan_versi("v2", *baru, {
    "model": cfg["model"], "C": cfg["C"], "val_macro_f1": float(b.val_macro_f1),
    "data_latih": f"train UTS (370) + {len(fb)} umpan balik simulasi, bobot {b.bobot}"})

per, ringkas = [], []
for v, k in (("v1", lama), ("v2", baru)):
    for nama, t, yy in (("umpan balik (ikut dilatih di v2)", fb.teks, fb.label.map(LABEL_MAP)),
                        ("cek akhir (tidak dilatih)", cek.teks, cek.label.map(LABEL_MAP)),
                        ("validation", va.text_raw, va.label_id), ("test (cek regresi)", te.text_raw, te.label_id)):
        p = k[2].predict(k[1].transform(t.map(k[0])))
        ringkas.append(dict(versi=v, data=nama, n=len(yy), benar=int((p == yy.to_numpy()).sum()),
                            macro_f1=f1_score(yy, p, average="macro")))
        if nama.startswith("cek"):
            per.append(pd.Series([ID2LABEL[i] for i in p], name=v))
        if nama.startswith("test") and v == "v2":
            pd.DataFrame(confusion_matrix(yy, p), index=[f"asli_{c}" for c in KELAS],
                         columns=[f"pred_{c}" for c in KELAS]).to_csv(ROOT / "results/confusion_matrix_test_v2.csv")
r = pd.DataFrame(ringkas).round(4)
r.to_csv(ROOT / "results/sebelum_sesudah.csv", index=False)
c = pd.concat([cek[["teks", "label"]].reset_index(drop=True), *per], axis=1)
c.to_csv(ROOT / "results/cek_akhir_sebelum_sesudah.csv", index=False)
print(r.to_string(index=False)); print(c.to_string())
