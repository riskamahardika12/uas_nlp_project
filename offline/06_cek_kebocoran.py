"""Kamus baru dapat menyamakan teks yang dulu berbeda (mis. 'bgus' dan 'bagus').
Skrip ini menghitung teks val/test yang jadi identik dengan train dan skor tanpa teks itu."""
import pandas as pd
from sklearn.metrics import f1_score

from umum import ROOT, muat_data
from src.inferensi import Prediktor

df = muat_data()
hasil = []
for v in ("v1", "v2"):
    m = Prediktor(v)
    df["b"] = df.text_raw.map(m.prep)
    df["p"] = m.model.predict(m.vec.transform(df.b))
    latih = set(df[df.split == "train"].b)
    for s in ("val", "test"):
        d = df[df.split == s]
        u = d[~d.b.isin(latih)]
        hasil.append(dict(versi=v, split=s, n=len(d), identik_dengan_train=len(d) - len(u),
                          macro_f1_semua=f1_score(d.label_id, d.p, average="macro"),
                          macro_f1_tanpa_identik=f1_score(u.label_id, u.p, average="macro")))
r = pd.DataFrame(hasil).round(4)
r.to_csv(ROOT / "results/cek_kebocoran.csv", index=False)
print(r.to_string(index=False))
