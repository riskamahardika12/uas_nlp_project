"""Simpan teks hasil preprocessing model terpilih ke data/data_bersih.csv."""
import json

from umum import ROOT, Preprocessor, muat_data

cfg = json.loads((ROOT / "models/v2/config.json").read_text(encoding="utf-8"))
df = muat_data()
df["text_clean"] = df.text_raw.map(Preprocessor(**cfg["preprocessing"]))
df[["id", "text_clean", "label", "label_id", "split"]].to_csv(ROOT / "data/data_bersih.csv", index=False)
print(len(df), "ulasan disimpan")
