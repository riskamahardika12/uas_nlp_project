# UAS NLP: Sentimen Ulasan Aplikasi DANA

Klasifikasi satu ulasan berbahasa Indonesia menjadi **negatif**, **netral**, atau **positif** dengan TF-IDF dan regresi logistik. Lanjutan proyek UTS.

I Kadek Riska Mahardika, 2313231046, IF23A. Mata kuliah Pemrosesan Bahasa Alami (MKP04), UHN I Gusti Bagus Sugriwa Denpasar.

## Menjalankan aplikasi (tanpa melatih ulang)

Butuh Python 3.12 atau 3.13.

```bash
git clone https://github.com/riskamahardika12/uas_nlp_project.git
cd uas_nlp_project
python -m venv .venv
.venv\Scripts\activate          # Windows; Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python prediksi.py "transfer cepat, aplikasinya mudah dan sangat membantu"
streamlit run app.py
```

Model sudah ada di `models/`, jadi tidak perlu unduhan tambahan. Pustaka dikunci di `requirements.txt` karena berkas `.joblib` harus dimuat dengan versi scikit-learn yang sama.

Di aplikasi ada tombol contoh ulasan, jadi demo bisa dilakukan tanpa mengetik. Jika versi model diganti di panel kiri, ulasan yang sama langsung dinilai ulang.

## Contoh input dan output (model v2)

| Input | Output |
|---|---|
| `transfer cepat, aplikasinya mudah dan sangat membantu` | positif (60%) |
| `saldo saya hilang padahal tidak ada transaksi` | negatif (46%) |
| `fiturnya bagus tapi biaya admin mahal dan kadang error` (sulit) | netral (40%) |
| `anti ribet, top banget` | positif (v1: negatif) |
| `monyet` (tidak ada kata yang dikenal) | belum dapat dinilai |
| *(kosong)* | ditolak: "Input kosong. Tulis satu ulasan terlebih dahulu." |

## Hasil

| Pengujian | v1 | v2 |
|---|---|---|
| Validasi silang bergrup (train+validation), macro-F1 | 0,484 | - |
| Validation (74 ulasan), macro-F1 | 0,491 | 0,492 |
| Test (72 ulasan), macro-F1 | 0,656 | 0,670 (cek regresi) |
| Cek akhir, 15 input simulasi | 7 benar | 12 benar |

Skor test lebih tinggi daripada validasi silang karena data uji hanya 72 ulasan (rentang bootstrap 95% untuk v1: 0,54 sampai 0,76). Validasi silang lebih mewakili kemampuan model.

Validasi manual label: 100 ulasan dilabeli peneliti, cocok dengan label bintang pada 65 ulasan (kappa 0,45). Hanya 14 dari 34 ulasan bintang 3 yang dinilai netral. Pada 30 ulasan yang dilabeli dua kali, 27 labelnya sama (kappa 0,84).

## Diagram pipeline

![Pipeline offline](docs/pipeline_offline.png)

![Pipeline online](docs/pipeline_online.png)

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit: input, validasi, prediksi, log, umpan balik |
| `prediksi.py` | Satu prediksi dari terminal |
| `bukti_evaluasi.py` | Menghitung ulang dan mencetak skor regresi logistik dan LinearSVC |
| `gambar_confusion_matrix.py` | Membuat gambar confusion matrix v1 dan v2 di `results/` |
| `anotasi.py` | Alat bantu validasi manual |
| `src/nlp_utils.py` | Preprocessing bersama (fungsi UTS + perbaikan UAS) |
| `src/inferensi.py` | Pemuatan model, validasi input, inferensi, log anonim |
| `offline/umum.py` | Konstanta, seed, dan fungsi yang dipakai skrip offline |
| `offline/00_data_bersih.py` | Menyimpan teks hasil preprocessing ke `data/data_bersih.csv` |
| `offline/01_eksperimen.py` | Validasi silang 7 varian preprocessing x 2 algoritme |
| `offline/02_latih_evaluasi.py` | Latih v1, evaluasi validation dan test, simpan artefak |
| `offline/03_simulasi_online.py` | Jalankan input simulasi di v1, hasilkan `logs/log_demo.csv` |
| `offline/04_perbaikan.py` | Siklus umpan balik, hasilkan v2 dan sebelum-sesudah |
| `offline/05_waktu_respons.py` | Ukur waktu respons |
| `offline/06_cek_kebocoran.py` | Cek teks identik antar-split setelah kamus baru |
| `models/v1`, `models/v2` | `model.joblib`, `tfidf.joblib`, `label_map.json`, `config.json` |
| `data/dataset_split.csv` | 516 ulasan dan split dari UTS (nama dan nomor disamarkan) |
| `data/data_bersih.csv` | Teks setelah preprocessing UAS |
| `data/input_simulasi.csv` | 30 input buatan untuk siklus umpan balik (bukan ulasan asli) |
| `data/annotation_sample.csv` | 100 ulasan sampel UTS dengan label manual |
| `data/umpan_balik_latih.csv` | 15 koreksi yang ikut dilatih pada v2 |
| `results/` | Bukti evaluasi (CSV dan JSON) |
| `logs/log_demo.csv` | Log anonim percobaan |
| `docs/` | Diagram pipeline (`.drawio` dan PNG) dan tangkapan layar aplikasi |
| `requirements.txt` | Pustaka dan versinya |
| `.streamlit/config.toml` | Pengaturan tampilan Streamlit |

## Mengulang pelatihan

```bash
cd offline
python 01_eksperimen.py
python 02_latih_evaluasi.py
python 03_simulasi_online.py
python 04_perbaikan.py
python 05_waktu_respons.py
python 06_cek_kebocoran.py
```

Seed: 42 (validasi silang memakai 42, 43, 44). TF-IDF hanya di-fit pada data latih.

## Versi model

- **v1**: regresi logistik, C = 0,3, 670 fitur, dilatih pada 370 ulasan train UTS.
- **v2**: konfigurasi sama, 682 fitur, ditambah 15 umpan balik simulasi. Dipakai pada demo (tag `v2`).

## Data, privasi, dan lisensi

- Data: ulasan publik aplikasi DANA (`id.dana`) di Google Play Store, 15 Oktober sampai awal November 2026, untuk keperluan akademik. Pengambilan dan audit data ada di [berkas UTS](https://drive.google.com/drive/folders/1eLkeeAAO9vTvu_whP1MWJPSE-IbDT_rF?usp=sharing).
- Log tidak menyimpan nama, akun, atau alamat IP. Teks hanya disimpan jika pengguna mencentang izin, dan disamarkan lebih dulu.
- Model dilatih sendiri, tanpa model pretrained. scikit-learn berlisensi BSD-3-Clause dan Streamlit Apache-2.0.
- Proyek ini tidak berafiliasi dengan DANA.

## Bantuan AI

Claude (Anthropic) membantu menulis kode, menjalankan eksperimen, menulis input simulasi, menghitung kecocokan label, dan menyusun draf laporan serta presentasi. Hasil dapat diperiksa dengan menjalankan ulang skrip di atas dan membandingkannya dengan `results/`.
