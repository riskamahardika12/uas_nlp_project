"""
Tahap offline 2: latih model terpilih, evaluasi, dan simpan artefak v1.

- TF-IDF dan model di-fit HANYA pada train.
- Kedua pendekatan dibandingkan pada validation.
- Hanya model terpilih (skor CV tertinggi) yang diuji pada test, satu kali.
"""
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from umum import (ID2LABEL, KELAS, LABEL_MAP, ROOT, SEED, TFIDF, Preprocessor, buat_model,
                  buat_vectorizer, muat_data, simpan_json)

AMBANG = 0.38  # keyakinan minimum, dipilih dari validation (results/ambang_validation.csv)


def ringkas(y, p, versi, split):
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    r = dict(versi=versi, split=split, n=len(y), macro_f1=f1_score(y, p, average="macro"),
             akurasi=accuracy_score(y, p))
    for i, k in enumerate(KELAS):
        r |= {f"precision_{k}": pr[i], f"recall_{k}": rc[i], f"f1_{k}": f1[i]}
    return r


def simpan_versi(versi, prep, vec, mdl, cfg):
    d = ROOT / "models" / versi
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, d / "tfidf.joblib")
    joblib.dump(mdl, d / "model.joblib")
    simpan_json({str(i): k for i, k in ID2LABEL.items()}, d / "label_map.json")
    simpan_json({"versi": versi, "seed": SEED, "preprocessing": prep.konfigurasi(),
                 "tfidf": {**{k: list(v) if isinstance(v, tuple) else v for k, v in TFIDF.items()},
                           "min_df": vec.min_df, "jumlah_fitur": len(vec.vocabulary_)},
                 "ambang_yakin": AMBANG,
                 "pustaka": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
                 **cfg}, d / "config.json")


if __name__ == "__main__":
    pilih = json.loads((ROOT / "results/konfigurasi_terpilih.json").read_text(encoding="utf-8"))
    df = muat_data()
    bagian = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    ytr = bagian["train"].label_id.to_numpy()
    terpilih = max(pilih, key=lambda m: pilih[m]["cv_macro_f1"])
    baris, simpan = [], {}
    for nama, k in pilih.items():
        prep = Preprocessor(**k["opsi"])
        vec = buat_vectorizer(k["min_df"])
        mdl = buat_model(nama, k["C"]).fit(vec.fit_transform(bagian["train"].text_raw.map(prep)), ytr)
        simpan[nama] = (prep, vec, mdl)
        X = vec.transform(bagian["val"].text_raw.map(prep))
        baris.append(ringkas(bagian["val"].label_id, mdl.predict(X), nama, "validation"))

    prep, vec, mdl = simpan[terpilih]
    Pv = mdl.predict_proba(vec.transform(bagian["val"].text_raw.map(prep)))
    benar = Pv.argmax(1) == bagian["val"].label_id.to_numpy()
    pd.DataFrame([dict(ambang=a, n_yakin=int((k := Pv.max(1) >= a).sum()), akurasi_yakin=benar[k].mean(),
                       n_kurang_yakin=int((~k).sum()), akurasi_kurang_yakin=benar[~k].mean())
                  for a in (0.36, 0.38, 0.40, 0.42, 0.45)]).round(3) \
        .to_csv(ROOT / "results/ambang_validation.csv", index=False)
    te = bagian["test"].copy()
    te["teks_bersih"] = te.text_raw.map(prep)
    X = vec.transform(te.teks_bersih)
    prob = mdl.predict_proba(X)
    te["pred_id"] = mdl.predict(X)
    te["prediksi"] = te.pred_id.map(ID2LABEL)
    te["keyakinan"] = prob.max(1).round(3)
    te["fitur_dikenal"] = np.diff(X.indptr)
    baris.append(ringkas(te.label_id, te.pred_id, "v1 " + terpilih, "test"))
    baris.append(ringkas(te.label_id, np.full(len(te), np.bincount(ytr).argmax()), "Kelas terbanyak", "test"))
    pd.DataFrame(baris).round(4).to_csv(ROOT / "results/hasil_evaluasi.csv", index=False)
    cm = confusion_matrix(te.label_id, te.pred_id)
    pd.DataFrame(cm, index=[f"asli_{k}" for k in KELAS], columns=[f"pred_{k}" for k in KELAS]) \
        .to_csv(ROOT / "results/confusion_matrix_test_v1.csv")
    te[["id", "text_raw", "teks_bersih", "score", "label", "prediksi", "keyakinan", "fitur_dikenal"]] \
        .to_csv(ROOT / "results/prediksi_test_v1.csv", index=False)

    # interval bootstrap 95% untuk macro-F1 test
    rng = np.random.default_rng(SEED)
    yt, yp = te.label_id.to_numpy(), te.pred_id.to_numpy()
    bs = [f1_score(yt[i], yp[i], average="macro", labels=[0, 1, 2], zero_division=0)
          for i in rng.integers(0, len(yt), (2000, len(yt)))]
    simpan_json({"macro_f1": round(f1_score(yt, yp, average="macro"), 4),
                 "ci95": np.percentile(bs, [2.5, 97.5]).round(3).tolist(), "bootstrap": 2000},
                ROOT / "results/bootstrap_test_v1.json")
    simpan_versi("v1", prep, vec, mdl, {"model": terpilih, "C": pilih[terpilih]["C"],
                                         "cv_macro_f1": pilih[terpilih]["cv_macro_f1"],
                                         "data_latih": "train UTS (370 ulasan)"})
    fitur = np.array(vec.get_feature_names_out())
    simpan_json({k: fitur[np.argsort(-mdl.coef_[i])[:12]].tolist() for i, k in enumerate(KELAS)},
                ROOT / "results/fitur_teratas_v1.json")
    print(pd.DataFrame(baris).round(3).T.to_string()); print(cm)
    print((ROOT / "results/bootstrap_test_v1.json").read_text())
