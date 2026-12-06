# Smart News — Klasifikasi Dokumen Berita

## Empat kelas
Olahraga, Politik, Ekonomi, Kesehatan.

## Isi
- `data/dataset_600_label_awal.xlsx`: metadata 600 berita beserta label awal otomatis.
- `data/matriks_tfidf_600.csv`: matriks TF-IDF 1.000 fitur.
- `data/idf_1000_kata.csv`: nilai IDF fitur.
- `train_model.py`: pelatihan Linear SVM dan evaluasi.
- `app.py`: aplikasi Streamlit untuk prediksi teks.
- `model/`: model Linear SVM kalibrasi dan metadata.

## Fitur aplikasi Smart News
- Klasifikasi judul atau teks berita tunggal.
- Pratinjau tujuh tahapan preprocessing.
- Klasifikasi batch melalui teks tempelan atau unggah CSV.
- Perbandingan dua hingga empat berita secara berdampingan.
- Distribusi probabilitas prediksi dan level confidence.
- Riwayat klasifikasi pada sesi aplikasi.
- Analitik performa model dan confusion matrix.
- Eksplorasi, pencarian, filter, dan unduhan dataset.

## Instalasi (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Catatan metodologis wajib
Dataset sumber memiliki kolom `kategori` yang seluruh nilainya "Berita", sehingga tidak menyediakan ground-truth empat kelas. Label empat kelas merupakan weak labels/label awal otomatis berdasarkan TF-IDF dan kata kunci. Sebelum laporan final, lakukan validasi manusia dan koreksi label sebelum pelatihan ulang.
