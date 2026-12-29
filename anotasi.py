"""
Alat bantu validasi manual 100 ulasan. Jalankan: streamlit run anotasi.py

Label diisi oleh MANUSIA. Bintang dan label otomatis sengaja disembunyikan
sampai selesai supaya tidak memengaruhi penilaian. Tersimpan setiap klik.
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import cohen_kappa_score

BERKAS = Path(__file__).resolve().parent / "data" / "annotation_sample.csv"
KELAS = ["negatif", "netral", "positif"]
st.set_page_config(page_title="Validasi manual", page_icon="📝")
df = pd.read_csv(BERKAS, dtype=str, keep_default_na=False)


def simpan(i, label):
    df.loc[i, "label_manual"] = label
    df.to_csv(BERKAS, index=False)
    st.session_state["riwayat"] = st.session_state.get("riwayat", []) + ([i] if label else [])


def batal():
    simpan(st.session_state["riwayat"].pop(), "")


st.title("Validasi manual label")
kosong = df.index[df.label_manual == ""]
selesai = len(df) - len(kosong)
st.progress(selesai / len(df), text=f"{selesai} dari {len(df)} ulasan")

if len(kosong):
    i = kosong[0]
    st.caption("Negatif: keluhan atau kecewa. Positif: pujian atau puas. "
               "Netral: campuran, pertanyaan, saran, atau tanpa sikap jelas.")
    with st.container(border=True):
        st.text(df.text_raw[i])
    for k, label in zip(st.columns(3), KELAS):
        k.button(label.capitalize(), key=f"{label}_{i}", on_click=simpan, args=(i, label), width="stretch")
    if st.session_state.get("riwayat"):
        st.button("Batalkan yang terakhir", on_click=batal)
else:
    st.success("Selesai. Semua ulasan sudah dilabeli.")
    sama = (df.label_manual == df.label_rating).mean()
    a, b = st.columns(2)
    a.metric("Kecocokan dengan label bintang", f"{sama:.0%}")
    b.metric("Cohen's kappa", f"{cohen_kappa_score(df.label_rating, df.label_manual):.2f}")
    st.write("Label bintang (baris) dan label manual (kolom):")
    st.table(pd.crosstab(df.label_rating, df.label_manual).reindex(index=KELAS, columns=KELAS, fill_value=0))
    st.write("Ulasan yang berbeda:")
    st.dataframe(df[df.label_manual != df.label_rating][["text_raw", "score", "label_rating", "label_manual"]])
