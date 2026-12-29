"""
Membuat gambar confusion matrix model v1 dan v2 pada data test (72 ulasan).
Jalankan: python gambar_confusion_matrix.py
Hasil: results/confusion_matrix_v1.png dan results/confusion_matrix_v2.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "offline"))
from umum import KELAS, muat_data  # noqa: E402
from src.inferensi import Prediktor  # noqa: E402

df = muat_data()
test = df[df.split == "test"]

for versi in ("v1", "v2"):
    m = Prediktor(versi)  # memuat model yang sudah dilatih, tanpa fit ulang
    prediksi = m.model.predict(m.vec.transform(test.text_raw.map(m.prep)))
    cm = confusion_matrix(test.label_id, prediksi)
    f1 = f1_score(test.label_id, prediksi, average="macro")

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=KELAS).plot(ax=ax, cmap="Blues", text_kw={"fontsize": 15})
    ax.set_title(f"Confusion Matrix {versi} (macro-F1 = {f1:.3f})")
    ax.set_xlabel("Label prediksi")
    ax.set_ylabel("Label asli")
    fig.tight_layout()
    tujuan = ROOT / "results" / f"confusion_matrix_{versi}.png"
    fig.savefig(tujuan, dpi=200)
    plt.close(fig)
    print(f"{versi}: macro-F1 = {f1:.3f}, disimpan ke {tujuan.relative_to(ROOT)}")
    print(cm)
