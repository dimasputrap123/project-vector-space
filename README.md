# Sistem Rekomendasi Himpunan Mahasiswa (VSM Engine)

**Implementasi Model Ruang Vektor dalam Pengenalan Himpunan Mahasiswa**

Studi Kasus: Kampus Wijaya Abadi | Mata Kuliah: Aljabar Linear & Matriks

---

## 📖 Deskripsi Proyek

Sistem rekomendasi berbasis **Vector Space Model (VSM)** yang membantu mahasiswa baru menemukan Himpunan Mahasiswa (Hima) yang sesuai dengan minat, bakat, dan aspirasi mereka. Sistem mentransformasikan narasi minat mahasiswa dan profil Hima menjadi vektor numerik multidimensi, lalu menghitung kemiripan menggunakan **Cosine Similarity**.

Proyek ini merupakan aplikasi praktis dari konsep Aljabar Linear:
- **Vektor** — representasi dokumen sebagai array frekuensi kata
- **Dot Product** — operasi perkalian titik antar vektor
- **Norma Vektor** — panjang/ magnitude vektor
- **Cosine Similarity** — kosinus sudut antar dua vektor

---

## 🛠 Tech Stack

| Layer | Teknologi |
|---|---|
| UI Framework | [Streamlit](https://streamlit.io/) 1.58 |
| Bahasa | Python 3.14 |
| Komputasi Matriks | [NumPy](https://numpy.org/) 2.5 |
| NLP Bahasa Indonesia | [Sastrawi](https://github.com/sastrawi/sastrawi) 1.0.1 (stemmer) |
| Data | JSON file (`data/hima.json`) |

---

## 🚀 Quick Start

### Prasyarat
- Python 3.10+
- pip

### Instalasi

```bash
# 1. Clone atau masuk ke direktori proyek
cd project-matriks

# 2. Buat virtual environment (direkomendasikan)
python3 -m venv venv
source venv/bin/activate

# 3. Install dependensi
pip install -r requirements.txt

# 4. Jalankan aplikasi
streamlit run app.py
```

Aplikasi akan terbuka di browser pada `http://localhost:8501`.

---

## 📐 Rumus Matematika

### Cosine Similarity

$$\text{Sim}(Q, D) = \frac{Q \cdot D}{\|Q\| \times \|D\|} = \frac{\sum_{i=1}^{n} q_i d_i}{\sqrt{\sum_{i=1}^{n} q_i^2} \times \sqrt{\sum_{i=1}^{n} d_i^2}}$$

Dimana:
- **Q** = vektor frekuensi kata dari query mahasiswa
- **D** = vektor frekuensi kata dari dokumen Hima
- **n** = jumlah kosakata unik (dimensi ruang vektor)
- Hasil berada dalam rentang **[0.0, 1.0]**

### Alur Pipeline

```
Input Query → Case Folding → Tokenisasi → Stopword Removal → Stemming (Sastrawi)
    → Vocabulary Builder → TF Vectorizer → Cosine Similarity → Ranking
```

---

## 📂 Struktur Proyek

```
project-matriks/
├── prd.md                    # Product Requirements Document
├── planning.md               # Arsitektur & rencana implementasi
├── TASKS.md                  # Breakdown 28 task (5 fase)
├── README.md                 # Dokumentasi (file ini)
├── requirements.txt          # Dependensi Python
├── app.py                    # Streamlit entry point
├── engine/
│   ├── __init__.py
│   ├── config.py             # Konstanta & loader stopwords
│   ├── preprocessing.py      # NLP pipeline (case fold → tokenize → stopword → stem)
│   └── vsm.py                # VSM engine (vocabulary, TF, dot product, norm, cosine)
├── data/
│   ├── hima.json             # 7 profil Hima
│   └── stopwords_id.txt      # 98 stopwords Bahasa Indonesia
└── tests/
    ├── __init__.py
    ├── test_preprocessing.py # 27 unit tests
    └── test_vsm.py           # 38 unit tests (engine + acceptance)
```

---

## 🖥️ Panduan Penggunaan

### 1. Input Minat
Masukkan narasi minat, bakat, dan fokus studi Anda di textarea (minimal 50 karakter).

Contoh:
> Saya suka dengan pemrograman web, mendesain UI/UX di Figma, dan tertarik mempelajari manajemen basis data untuk sistem informasi perusahaan.

### 2. Lihat Hasil Rekomendasi
Sistem menampilkan daftar Hima yang diurutkan berdasarkan persentase kecocokan:
- 🟢 ≥60% — Kecocokan tinggi
- 🟠 ≥30% — Kecocokan sedang
- 🔴 <30% — Kecocokan rendah

### 3. Analisis Rumus
Klik **📐 Lihat Analisis Rumus** pada kartu Hima untuk melihat:
1. Irisan kosakata (token yang cocok setelah preprocessing)
2. Vektor Query (Q) dan Vektor Dokumen (D)
3. Perhitungan Dot Product term-by-term
4. Panjang vektor ‖Q‖ dan ‖D‖
5. Substitusi penuh ke rumus Cosine Similarity
6. Nilai akhir kemiripan

---

## 🧪 Testing

```bash
# Aktifkan virtual environment
source venv/bin/activate

# Jalankan seluruh test suite
python -m unittest discover tests/ -v

# Atau jalankan file spesifik
python -m unittest tests/test_preprocessing.py -v
python -m unittest tests/test_vsm.py -v
```

**65 unit tests** mencakup:
| Kategori | Jumlah |
|---|---|
| Preprocessing (case fold, tokenize, stopword, stem, validasi) | 27 |
| VSM Math (vocabulary, TF, dot product, norm, cosine) | 17 |
| Acceptance (ortogonal, identik, stemming robustness, zero-norm) | 7 |
| Integration (orchestrator, real data) | 5 |
| Edge cases (empty, boundary, error handling) | 9 |

---

## 👨‍🏫 Konteks Akademik

Proyek ini dikerjakan dalam rangka mata kuliah **Aljabar Linear dan Matriks**. Seluruh operasi vektor (`dot_product`, `vector_norm`, `term_frequency_vector`) diimplementasikan dengan **loop manual eksplisit** — tidak menggunakan `numpy.dot`, `numpy.linalg.norm`, atau `collections.Counter` — sehingga proses komputasi dapat ditelusuri dan dinilai secara akademik (sesuai PRD FR-3).

---

## 📝 Lisensi

Proyek akademik — penggunaan terbatas untuk keperluan pendidikan.
