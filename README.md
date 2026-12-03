# Klasifikasi Kulit Mpox: CNN vs CNN Modifikasi vs YOLO11n-cls

**Perbandingan CNN, CNN Modifikasi, dan Inovasi YOLO11n-cls dalam Klasifikasi Kulit Mpox: Pendekatan Transfer Learning untuk Mengatasi Overfitting**

Tugas Kelompok 2 — Program Studi S1 Sains Data, Fakultas Informatika, Telkom University Kampus Surabaya.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Task](https://img.shields.io/badge/Task-Image%20Classification-green)
![Model](https://img.shields.io/badge/Model-CNN%20%7C%20YOLO11n--cls-orange)

---

## Daftar Isi

- [Deskripsi Singkat](#deskripsi-singkat)
- [Tim Penyusun](#tim-penyusun)
- [Dataset](#dataset)
- [Metodologi](#metodologi)
- [Arsitektur Model](#arsitektur-model)
- [Pengaturan Eksperimen](#pengaturan-eksperimen)
- [Hasil](#hasil)
- [Kesimpulan](#kesimpulan)
- [Struktur Repositori](#struktur-repositori)
- [Cara Menjalankan](#cara-menjalankan)
- [Referensi](#referensi)

---

## Deskripsi Singkat

Mpox (sebelumnya monkeypox) menjadi perhatian kesehatan global. Pada Agustus 2024, WHO menetapkan lonjakan Mpox sebagai *public health emergency of international concern* (PHEIC). Diagnosis klinis tahap awal sulit karena lesi Mpox mirip dengan cacar air (chickenpox) dan campak (measles), sementara penilaian visual bergantung pada tenaga ahli yang jumlahnya terbatas.

Proyek ini membandingkan **tiga model deep learning** untuk mengklasifikasikan citra lesi kulit ke dalam **enam kelas**:

1. **CNN-Scratch**: CNN sederhana yang dilatih dari awal.
2. **CNN Modifikasi**: CNN hasil modifikasi yang dilatih dari awal.
3. **YOLO11n-cls**: model klasifikasi berbasis transfer learning (bobot awal ImageNet).

Tujuan penelitian:

1. Membandingkan kinerja ketiga model.
2. Mengidentifikasi kelas yang paling sering salah diklasifikasikan.
3. Menganalisis kelebihan dan keterbatasan tiap model, termasuk apakah transfer learning membantu mengurangi overfitting dibandingkan CNN yang dilatih dari nol.

## Tim Penyusun

| Nama | NIM |
|------|-----|
| Reshanny Hanjun Anggraeni | 108102530012 |
| Asael Elnathan Siagian | 108102500032 |
| Raffata Arkan Fitrasya | 108102500011 |

## Dataset

**Monkeypox Skin Lesion Dataset (MSLD) v2.0** — enam kelas:

| No | Kelas |
|----|-------|
| 1 | Chickenpox |
| 2 | Cowpox |
| 3 | HFMD (Hand, Foot, and Mouth Disease) |
| 4 | Healthy |
| 5 | Measles |
| 6 | Monkeypox |

Karakteristik dataset:

- Tersedia dalam **lima fold**. Setiap fold berisi data asli (*Original*) yang dibagi menjadi **Train**, **Valid**, dan **Test**, serta data hasil augmentasi (*Augmented*) yang hanya dipakai untuk pelatihan. Dengan begitu, data Valid dan Test tidak pernah dipakai sebagai data latih.
- **Distribusi kelas tidak seimbang**: Monkeypox dan Chickenpox adalah kelas mayoritas, sedangkan Cowpox dan HFMD adalah kelas minoritas.

> Dataset tidak disertakan di repositori ini. Silakan unduh dari sumber aslinya dan letakkan sesuai bagian [Cara Menjalankan](#cara-menjalankan).

## Metodologi

### Preprocessing

1. **Resize** citra menjadi **224 × 224** piksel dengan interpolasi `INTER_AREA`.
2. Konversi ke ruang warna **LAB**, lalu terapkan **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) **hanya pada kanal L** untuk mempertegas kontras lokal pada area lesi.

### Penanganan Ketidakseimbangan Kelas

Pada saat training, data asli (`FOLDS`) **digabungkan** dengan data augmentasi (`FOLDS_AUG`) agar model tidak bias ke kelas mayoritas dan dapat mengenali kelas minoritas dengan lebih baik.

### Evaluasi

- **5-fold cross validation**, dengan pengujian pada data Testing yang terpisah di tiap fold.
- Metrik: **Confusion Matrix, Accuracy, Precision, Recall, F1-Score, ROC-AUC** (macro/one-vs-rest untuk enam kelas).
- Hasil dilaporkan sebagai rata-rata dan standar deviasi lima fold.

## Arsitektur Model

| Model | Deskripsi | Bobot Awal |
|-------|-----------|------------|
| **CNN-Scratch** | Dua blok konvolusi (kernel 5×5, 20 dan 50 channel) dengan ReLU dan MaxPool 3×3, satu lapisan fully connected, keluaran LogSoftmax (6 kelas) | Tidak ada (dari nol) |
| **CNN Modifikasi** | CNN hasil modifikasi, dilatih dari nol | Tidak ada (dari nol) |
| **YOLO11n-cls** | Varian nano klasifikasi YOLO11 (± 2,8 juta parameter) | Pretrained ImageNet |

> **Catatan:** isi bagian modifikasi pada CNN Modifikasi (misalnya penambahan lapisan konvolusi, batch normalization, dropout, atau perubahan fungsi aktivasi) sesuai kode yang sebenarnya dibuat.

## Pengaturan Eksperimen

| Parameter | CNN (Scratch & Modifikasi) | YOLO11n-cls |
|-----------|----------------------------|-------------|
| Optimizer | Adam | Konfigurasi standar Ultralytics |
| Learning rate | 0,001 | Konfigurasi standar Ultralytics |
| Fungsi loss | Cross-Entropy (NLLLoss pada keluaran LogSoftmax) | Konfigurasi standar Ultralytics |
| Epoch | 100 | 10 |
| Ukuran input | 224 × 224 | 224 × 224 |
| Validasi | 5-fold cross validation | 5-fold cross validation |

## Hasil

### Kurva Pelatihan dan Overfitting

| Model | Training Loss | Validation Loss | Kesimpulan |
|-------|---------------|-----------------|------------|
| CNN-Scratch | Mendekati nol pada sekitar epoch ke-20 | Terus meningkat hingga sekitar 8–10 pada epoch ke-100 | **Overfitting ekstrem** |
| CNN Modifikasi | Mendekati nol pada sekitar epoch ke-20 | Terus meningkat hingga sekitar 8–10 pada epoch ke-100 | **Overfitting ekstrem** |
| YOLO11n-cls | Menurun | Menurun dan stabil di bawah 0,8 (10 epoch) | **Tidak overfitting** |

### Rata-Rata 5-Fold (YOLO11n-cls, data Testing)

| Metrik | Nilai | Persentase |
|--------|-------|------------|
| Akurasi | 0,7890 | 78,90% |
| Presisi | 0,7889 | 78,90% |
| Recall | 0,7890 | 78,90% |
| F1-Score | 0,7829 | 78,29% |
| ROC-AUC | 0,9465 | 94,65% |

### Hasil per Fold (YOLO11n-cls)

| Fold | Akurasi | Presisi | Recall | F1-Score | ROC-AUC |
|------|---------|---------|--------|----------|---------|
| 1 | 83,78% | 83,97% | 83,30% | 83,30% | 93,93% |
| 2 | 73,17% | 71,04% | 73,17% | 71,69% | 91,54% |
| 3 | 78,31% | 78,23% | 78,13% | 77,51% | 95,22% |
| 4 | 75,31% | 76,18% | 75,31% | 75,47% | 95,11% |
| 5 | 84,13% | 85,02% | 84,13% | 83,47% | 97,46% |

Akurasi tertinggi pada Fold 5 (84,13%) dan terendah pada Fold 2 (73,17%). Seluruh fold memiliki ROC-AUC di atas 91%.

### Analisis Confusion Matrix (YOLO11n-cls)

**Kelas yang dikenali dengan baik:**

- HFMD (akurasi hingga 92–100%)
- Healthy (hingga 95–100%)
- Monkeypox (konsisten 80–96%)

**Kesalahan klasifikasi paling sering:**

- Measles sering diprediksi sebagai HFMD (33%) dan Chickenpox (17%).
- Chickenpox sering tertukar dengan Monkeypox (33%).
- Cowpox sering terkecoh sebagai HFMD dan Monkeypox.

Penyebabnya adalah kemiripan visual lesi antar penyakit. Pada resolusi 224×224, tekstur dan warna ruam hampir identik.

### Kelebihan dan Keterbatasan YOLO11n-cls

**Kelebihan**

- Efisien: hanya 10 epoch untuk mencapai akurasi 78,90% dan ROC-AUC 94,65%.
- Berhasil mengatasi overfitting yang dialami CNN dari nol.
- Bekerja baik bersama preprocessing CLAHE.

**Keterbatasan**

- Masih kesulitan membedakan Measles, Chickenpox, dan Cowpox.
- Performa bergantung pada augmentasi data karena jumlah data asli tidak besar.
- Secara komputasi lebih berat dan butuh memori GPU lebih besar dibanding CNN sederhana.

## Kesimpulan

1. **CNN konvensional belum mampu mengklasifikasi dengan baik.** CNN-Scratch dan CNN Modifikasi mengalami overfitting ekstrem: training loss mendekati nol, tetapi validation loss meningkat tajam.
2. **YOLO11n-cls berhasil mengatasi overfitting.** Transfer learning membuat model konvergen dalam 10 epoch dengan kurva validasi stabil, rata-rata akurasi 78,90% dan ROC-AUC 94,65%.
3. **Performa antar-fold relatif stabil**, dengan ROC-AUC di atas 91% pada semua fold.
4. **Kemiripan visual menjadi tantangan utama**, terutama antara Measles dan Chickenpox. Fitur tambahan atau resolusi citra yang lebih tinggi diperlukan untuk memisahkannya.

## Struktur Repositori

> Sesuaikan dengan isi repositori yang sebenarnya.

```
IPSD-Deep-Learning-Studi-Kasus-Mpox/
├── README.md
├── data/                  # dataset MSLD v2.0 (tidak di-commit)
│   ├── FOLDS/             # data asli (Train / Valid / Test per fold)
│   └── FOLDS_AUG/         # data augmentasi (khusus training)
├── notebooks/             # notebook CNN-Scratch, CNN Modifikasi, YOLO11n-cls
├── results/               # kurva loss, confusion matrix, tabel metrik
└── requirements.txt
```

## Cara Menjalankan

> Sesuaikan perintah dengan kode di repositori.

```bash
# 1. Clone repositori
git clone https://github.com/asaelelnathan0307-ui/IPSD-Deep-Learning-Studi-Kasus-Mpox.git
cd IPSD-Deep-Learning-Studi-Kasus-Mpox

# 2. Instal dependensi
pip install -r requirements.txt
# contoh paket utama: torch, torchvision, ultralytics, opencv-python, scikit-learn, numpy, pandas, matplotlib

# 3. Letakkan dataset MSLD v2.0 pada folder data/ (FOLDS dan FOLDS_AUG)

# 4. Jalankan notebook sesuai urutan:
#    CNN-Scratch -> CNN Modifikasi -> YOLO11n-cls
```

## Referensi

1. World Health Organization, "WHO Director-General declares mpox outbreak a public health emergency of international concern," 14 Aug. 2024. https://www.who.int/news/item/14-08-2024-who-director-general-declares-mpox-outbreak-a-public-health-emergency-of-international-concern
2. S. N. Ali et al., "Monkeypox skin lesion detection using deep learning models: A feasibility study," arXiv:2207.03342, 2022.
3. G. Litjens et al., "A survey on deep learning in medical image analysis," *Med. Image Anal.*, vol. 42, pp. 60–88, 2017.
4. M. Buda, A. Maki, and M. A. Mazurowski, "A systematic study of the class imbalance problem in convolutional neural networks," *Neural Netw.*, vol. 106, pp. 249–259, 2018.
5. S. N. Ali et al., "A web-based mpox skin lesion detection system using state-of-the-art deep learning models considering racial diversity," *Biomed. Signal Process. Control*, Art. no. 106742, 2024.
6. L. A. Susanto, A. Nilogiri, and L. Handayani, "Klasifikasi citra lesi kulit serupa virus monkeypox menggunakan VGG-19 convolutional neural network," *JUSTINDO*, vol. 8, no. 1, pp. 1–9, 2023.
7. G. Jocher and J. Qiu, "Ultralytics YOLO11," 2024. https://github.com/ultralytics/ultralytics
8. P. Taruno et al., "Monkeypox classification based on skin images using CNN: EfficientNet-B0," *E3S Web Conf.*, vol. 465, Art. no. 02031, 2023.
9. H. K. Prakash and C. H. Martin, "Detecting overfitting in Neural Networks during long-horizon grokking using Random Matrix Theory," arXiv:2605.12394, 2026.
10. M. Wang, Y. Deng, and J. Li, "Survey on Transfer Learning Applied to Computer Vision Problems," arXiv:2409.07736, 2024.
11. A. Ray, A. K. Das, and S. K. Ghosh, "Decoding skin cancer classification: perspectives, insights, and advances through researchers' lens," *Scientific Reports*, vol. 14, no. 1, p. 30542, 2024.
12. K. Halloum, A. Al-Najjar, and M. Al-Haddad, "Enhancing Medical Image Classification through Transfer Learning and CLAHE Optimization," *Current Medical Imaging*, vol. 21, 2025.
13. S. Mehmood, M. A. Khan, and R. Hussain, "Improved leukocyte classification in bone marrow cytology using convolutional neural network with contrast enhancement," *Scientific Reports*, vol. 15, no. 1, p. 30466, 2025.

---

> **Disclaimer:** Proyek ini dibuat untuk tujuan akademik dan bukan alat diagnosis medis.
