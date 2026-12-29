"""Aplikasi demo (tahap online). Jalankan: streamlit run app.py"""
import streamlit as st

from src.inferensi import MAKS_KARAKTER, Prediktor, catat_log, daftar_versi

st.set_page_config(page_title="Sentimen Ulasan DANA", page_icon="💬", layout="centered")
WARNA = {"negatif": "red", "netral": "gray", "positif": "green"}
KELAS = list(WARNA)
CONTOH = {
    "Pujian": "transfer cepat, aplikasinya mudah dan sangat membantu",
    "Keluhan": "saldo saya hilang padahal tidak ada transaksi",
    "Campuran (sulit)": "fiturnya bagus tapi biaya admin mahal dan kadang error",
    "Beda v1 dan v2": "anti ribet, top banget",
    "Kata tak dikenal": "monyet",
    "Kosong": "",
}


def pakai_contoh(nama):
    st.session_state["ulasan"] = CONTOH[nama]
    st.session_state["jalankan"] = True


def analisis(model, teks):
    h = model.prediksi(teks)
    catat_log(h)
    st.session_state.update(hasil=h, teks=teks, terkirim=False)


@st.cache_resource
def muat(versi):
    return Prediktor(versi)


st.title("Sentimen Ulasan Aplikasi DANA")
st.caption("Proyek UAS NLP. Bukan aplikasi resmi DANA.")
versi = st.sidebar.selectbox("Versi model", daftar_versi())
model = muat(versi)
st.sidebar.write(f"Model: {model.config['model']}, {model.config['tfidf']['jumlah_fitur']} fitur TF-IDF")
st.sidebar.write("Log tidak menyimpan identitas. Teks ulasan hanya disimpan jika kamu mengizinkannya.")

st.write("Klik salah satu contoh, atau tulis ulasan sendiri:")
kolom = st.columns(3) + st.columns(3)
for k, nama in zip(kolom, CONTOH):
    k.button(nama, key=f"contoh_{nama}", on_click=pakai_contoh, args=(nama,), width="stretch")

with st.form("form_ulasan"):
    teks = st.text_area("Tulis satu ulasan", key="ulasan", placeholder="Contoh: saldo hilang padahal tidak transaksi",
                        help=f"Maksimal {MAKS_KARAKTER} karakter")
    kirim = st.form_submit_button("Analisis", type="primary")

lama = st.session_state.get("hasil")
if kirim or st.session_state.pop("jalankan", False):
    analisis(model, teks)
elif lama and lama["versi_model"] != versi:  # versi diganti: nilai ulang ulasan yang sama
    analisis(model, st.session_state["teks"])

h = st.session_state.get("hasil")
if h:
    if h["status"] == "ditolak":
        st.error(h["pesan"])
    else:
        if h["status"] == "tidak_dikenal":
            st.warning(h["pesan"])
        else:
            st.subheader(f"Sentimen: :{WARNA[h['prediksi']]}[{h['prediksi'].upper()}]")
            if h["pesan"]:
                st.warning(h["pesan"])
            for k, p in h["probabilitas"].items():
                st.progress(p, text=f"{k}: {p:.0%}")
            if h["fitur_berpengaruh"]:
                st.write("Kata paling berpengaruh: " + ", ".join(f"`{k}`" for k, _ in h["fitur_berpengaruh"]))
        st.caption(f"Teks setelah preprocessing: {h['teks_bersih'] or '(kosong)'} | "
                   f"{h['waktu_respons_ms']} ms | model {h['versi_model']}")
        if st.session_state.get("terkirim"):
            st.success("Terima kasih, masukan sudah dicatat.")
        else:
            with st.form("form_umpan_balik"):
                st.write("Apakah hasilnya tepat?")
                label = st.radio("Label yang benar", KELAS, horizontal=True, key="label_" + h["id_log"],
                                 index=KELAS.index(h["prediksi"]) if h["prediksi"] else None)
                izin = st.checkbox("Izinkan teks ulasan ini disimpan (disamarkan) untuk perbaikan model",
                                   key="izin_" + h["id_log"])
                if st.form_submit_button("Kirim masukan") and label:
                    catat_log(h, "benar" if label == h["prediksi"] else "koreksi", label,
                              st.session_state["teks"] if izin else None)
                    st.session_state["terkirim"] = True
                    st.rerun()
