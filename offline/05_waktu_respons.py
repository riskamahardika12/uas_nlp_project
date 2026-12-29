"""Waktu respons: 146 ulasan validation+test x 5 ulangan, satu per satu, per versi model."""
import numpy as np
import pandas as pd

from umum import ROOT, muat_data
from src.inferensi import Prediktor

t = muat_data().query("split != 'train'").text_raw.tolist()
hasil = []
for v in ("v1", "v2"):
    m = Prediktor(v)
    m.prediksi("pemanasan")
    ms = np.array([m.prediksi(x)["waktu_respons_ms"] for _ in range(5) for x in t])
    hasil.append(dict(versi=v, percobaan=len(ms), rata_ms=ms.mean(), median_ms=np.median(ms),
                      p95_ms=np.percentile(ms, 95), maks_ms=ms.max()))
r = pd.DataFrame(hasil).round(2)
r.to_csv(ROOT / "results/waktu_respons.csv", index=False)
print(r.to_string(index=False))
