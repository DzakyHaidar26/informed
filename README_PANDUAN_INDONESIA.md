# Aplikasi Analisis Sentimen Bahasa Indonesia (IndoBERT + Streamlit)

Paket pemula untuk membuat aplikasi analisis sentimen dengan:
1. Prediksi teks tunggal.
2. Confidence score untuk Positif dan Negatif.
3. Batch prediction dari CSV atau Excel `.xlsx`.
4. Preview hasil dan download CSV.
5. Dashboard pie chart, bar chart, dan WordCloud positif/negatif.
6. File model IndoBERT terpisah dari aplikasi web.

## Dataset yang digunakan

Letakkan file `HASIL_TUGAS_SCRAPING.xlsx` di Google Colab saat training.
Script mengambil:
- Sheet `Neobank_Bintang_5` -> label Positif (1)
- Sheet `Neobank_Bintang_1` -> label Negatif (0)

Sheet `YouTube` tidak digunakan untuk training awal karena belum memiliki label. Komentar YouTube dapat dianalisis setelah model selesai dilatih.

Catatan: rating bintang dipakai sebagai label proksi. Karena model dilatih pada ulasan neobank, hasil pada komentar YouTube dapat mengalami perbedaan domain dan perlu dicek manual.

## BAGIAN 1 — Training model di Google Colab

Training IndoBERT sebaiknya dilakukan di Google Colab dengan GPU.

1. Buka https://colab.research.google.com/
2. Buat notebook baru.
3. Pilih menu `Runtime` -> `Change runtime type` -> `T4 GPU` (jika tersedia).
4. Upload dua file berikut ke Colab:
   - `train_model.py`
   - `HASIL_TUGAS_SCRAPING.xlsx`
5. Jalankan cell berikut:

```python
!pip install -q transformers==5.27.1 accelerate==1.16.0 scikit-learn openpyxl
```

6. Jalankan training:

```python
!python train_model.py
```

7. Tunggu training selesai. Script akan menampilkan classification report dan confusion matrix.
8. Unduh file model:

```python
from google.colab import files
files.download("model_sentimen_neobank.zip")
```

Jika proses training terputus, periksa apakah file Excel dan script sudah ada di panel Files Colab. Training dapat memerlukan waktu cukup lama.

## BAGIAN 2 — Siapkan folder aplikasi di Windows

1. Ekstrak ZIP proyek ini.
2. Salin `model_sentimen_neobank.zip` hasil training ke folder proyek.
3. Klik kanan ZIP model -> Extract All.
4. Pastikan struktur folder menjadi seperti ini:

```text
indo_sentiment_project/
├── app.py
├── train_model.py
├── requirements.txt
├── sample_demo_50_ulasan.csv
└── model_sentimen_neobank/
    ├── config.json
    ├── model.safetensors (atau pytorch_model.bin)
    ├── tokenizer files...
    └── laporan_evaluasi.txt
```

Folder `model_sentimen_neobank` harus sejajar dengan `app.py`, bukan berada di dalam folder lain. Gunakan Transformers 5.27.1 di komputer agar sama dengan versi yang digunakan saat training.

## BAGIAN 3 — Jalankan aplikasi web

1. Instal Python 3.11 (disarankan) atau 3.10 dari https://www.python.org/downloads/
2. Saat instalasi, centang `Add Python to PATH`.
3. Buka folder proyek di File Explorer.
4. Klik address bar folder, ketik `cmd`, lalu tekan Enter.
5. Buat virtual environment:

```bash
py -m venv .venv
```

6. Aktifkan:

```bash
.venv\Scripts\activate
```

7. Instal library:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

8. Jalankan aplikasi:

```bash
streamlit run app.py
```

9. Browser akan membuka alamat lokal, biasanya `http://localhost:8501`.

## BAGIAN 4 — Cara demo di kelas

### Demo A: Prediksi teks tunggal
1. Buka tab `Prediksi Teks`.
2. Masukkan komentar, misalnya:
   `Aplikasi sangat bagus dan mudah digunakan.`
3. Klik `Prediksi Sentimen`.
4. Tampilkan label, probabilitas Positif, probabilitas Negatif, dan confidence score.

### Demo B: Batch prediction
1. Buka tab `Batch Prediction`.
2. Upload `sample_demo_50_ulasan.csv` atau file Excel `.xlsx`.
3. Jika Excel memiliki beberapa sheet, pilih sheet yang ingin dianalisis.
4. Pilih kolom `Teks` (untuk file contoh) atau `Teks Bersih` (untuk workbook scraping).
5. Klik `Analisis Semua Data`.
5. Tampilkan preview hasil.
6. Klik `Download Hasil (CSV)`.

### Demo C: Dashboard
1. Setelah batch prediction selesai, buka tab `Dashboard`.
2. Tampilkan jumlah Positif dan Negatif.
3. Tampilkan pie chart dan bar chart.
4. Tampilkan WordCloud positif dan negatif.

## Fitur error handling

Aplikasi memberi peringatan jika:
- File bukan CSV atau XLSX.
- File kosong.
- Tidak ada baris data.
- Kolom teks kosong.
- Teks kosong setelah cleaning.
- Folder model belum dipasang.

## Catatan penting tentang confidence score

Probabilitas softmax adalah skor keyakinan model, bukan jaminan prediksi benar. Untuk pelaporan ilmiah, tetap gunakan data test terpisah dan tampilkan accuracy, precision, recall, F1-score, serta confusion matrix.

## Struktur metode penelitian / presentasi

1. Pengumpulan data: Google Play dan YouTube.
2. Pelabelan: bintang 5 = positif, bintang 1 = negatif.
3. Preprocessing: cleaning teks.
4. Pembagian data: 70% train, 15% validation, 15% test.
5. Fine-tuning: IndoBERT.
6. Evaluasi: accuracy, precision, recall, F1-score, confusion matrix.
7. Deployment: model disimpan dan dipanggil oleh Streamlit.
8. Pengujian aplikasi: single prediction, batch prediction, dashboard.
