# Product Requirements Document (PRD)

## 1. Metadata Proyek
*   **Nama Proyek:** Implementasi Model Ruang Vektor (VSM) dalam Pengenalan Himpunan Mahasiswa
*   **Studi Kasus:** Kampus Wijaya Abadi
*   **Konteks Akademik:** Proyek Mata Kuliah Aljabar Linear dan Matriks
*   **Versi:** 1.0.0
*   **Target Pengguna:** Mahasiswa Baru Kampus Wijaya Abadi
*   **Status Dokumen:** Approved / Ready for Implementation

---

## 2. Latar Belakang & Tujuan
### Latar Belakang
Mahasiswa baru di Kampus Wijaya Abadi seringkali menghadapi kesulitan dalam menentukan Himpunan Mahasiswa (Hima) yang selaras dengan minat, keahlian, dan aspirasi karier mereka. Deskripsi program kerja dan visi-misi Hima yang variatif sering kali tidak tersampaikan dengan efektif melalui pencarian berbasis kata kunci kaku (*exact match*). 

Proyek ini dirancang untuk menyelesaikan masalah tersebut dengan menerapkan **Vector Space Model (VSM)**. Melalui pendekatan Aljabar Linear, narasi minat mahasiswa dan profil Hima ditransformasikan menjadi vektor numerik multidimensi. Tingkat kemiripan dan relevansi dihitung secara objektif menggunakan nilai kosinus sudut di antara vektor-vektor tersebut (*Cosine Similarity*).

### Tujuan Proyek
1.  **Aplikasi Praktis Aljabar Linear:** Mentransformasikan teori abstrak (Vektor, *Dot Product*, Norma Vektor, dan *Cosine Similarity*) menjadi solusi perangkat lunak fungsional.
2.  **Sistem Rekomendasi Kontekstual:** Menyediakan sistem penunjang keputusan bagi mahasiswa baru berbasis kemiripan semantik/tekstual yang akurat.

---

## 3. Arsitektur Matematika (Core Engine)

Sistem ini merepresentasikan dokumen teks ke dalam ruang vektor, di mana setiap kata unik dalam korpus bertindak sebagai dimensi (*axis*) dari ruang tersebut.

### 3.1 Alur Matematis Engine
1.  **Vektorisasi (Term Frequency):**
    Membentuk indeks kosakata unik (*Vocabulary*) $V$ dari seluruh dokumen Hima.
    $$V = [w_1, w_2, w_3, \dots, w_n]$$
    
    Setiap Query mahasiswa ($Q$) dan Dokumen Hima ($D$) ditransformasikan menjadi vektor frekuensi kata:
    $$ec{Q} = [q_1, q_2, q_3, \dots, q_n]$$
    $$ec{D} = [d_1, d_2, d_3, \dots, d_n]$$

2.  **Kalkulasi Kedekatan Vektor (Cosine Similarity):**
    Menghitung nilai kosinus sudut antara vektor Query dan Dokumen untuk menentukan derajat kemiripan.
    $$	ext{Cosine Similarity}(ec{Q}, ec{D}) = rac{ec{Q} \cdot ec{D}}{\|ec{Q}\| \|ec{D}\|} = rac{\sum_{i=1}^{n} q_i d_i}{\sqrt{\sum_{i=1}^{n} q_i^2} \sqrt{\sum_{i=1}^{n} d_i^2}}$$

---

## 4. Alur Kerja Sistem (System Workflow)

Proses pemrosesan dari teks mentah hingga visualisasi matriks digambarkan melalui diagram urutan berikut:

```mermaid
sequenceDiagram
    autonumber
    actor Mahasiswa as Mahasiswa Baru
    participant UI as Frontend Interface
    participant Engine as NLP & VSM Engine (Backend)
    participant DB as Data Storage (JSON/SQLite)

    Mahasiswa->>UI: Input narasi minat & bakat (Textarea)
    UI->>Engine: Kirim raw query string
    Note over Engine: Text Preprocessing:<br/>1. Case Folding<br/>2. Filtering (Stopwords)<br/>3. Stemming (Sastrawi)
    Engine->>DB: Request data deskripsi seluruh Hima
    DB-->>Engine: Return list dokumen Hima
    Note over Engine: Pembentukan Vektor numerik<br/>& Kalkulasi Cosine Similarity
    Engine-->>UI: Return data ranking Hima & Breakdown Rumus
    UI->>Mahasiswa: Tampilkan rekomendasi terurut & transparansi hitungan math
```

---

## 5. Fitur & Persyaratan Fungsional

### FR-1: Antarmuka Input Eksplorasi Minat
*   **Deskripsi:** Form input berbasis teks bebas bagi mahasiswa untuk menceritakan minat mereka.
*   **Kriteria Penerimaan:**
    *   Menyediakan komponen `textarea` dengan batasan minimal 50 karakter.
    *   Sistem wajib menolak input yang hanya berisi angka atau simbol/karakter khusus (*input validation validation*).

### FR-2: Modul Pemrosesan Teks (NLP Preprocessing)
*   **Deskripsi:** Komponen backend untuk menormalisasi teks Bahasa Indonesia sebelum dikonversi menjadi angka.
*   **Kriteria Penerimaan:**
    *   Melakukan pembuangan kata sambung (*stopword removal*).
    *   Mengubah kata berimbuhan menjadi kata dasar (*stemming*) memanfaatkan algoritma Sastrawi.

### FR-3: VSM & Cosine Similarity Processor (Core Execution)
*   **Deskripsi:** Mesin kalkulasi aljabar linear.
*   **Kriteria Penerimaan:**
    *   Fungsi operasi *Dot Product* dan *Vector Norm* wajib ditulis secara eksplisit (eksekusi manual array) untuk keperluan penilaian akademik.
    *   Output berupa nilai numerik *float* rentang `0.0` hingga `1.0`.

### FR-4: Dashboard Hasil & Transparansi Rumus
*   **Deskripsi:** Tampilan hasil rekomendasi terurut yang transparan.
*   **Kriteria Penerimaan:**
    *   Menampilkan kartu nama Hima yang diurutkan dari persentase kecocokan tertinggi (*descending order*).
    *   Menyediakan tombol detail untuk memunculkan modal/collapse area yang berisi visualisasi nilai komponen rumus: Nilai $ec{Q} \cdot ec{D}$, panjang $\|ec{Q}\|$, dan panjang $\|ec{D}\|$.

---

## 6. Rekomendasi Tech Stack (Level Proyek Kuliah)

Arsitektur teknologi dipilih berdasarkan kemudahan implementasi, keandalan pustaka matematika, dan efisiensi waktu demo:

```mermaid
graph TD
    subgraph Frontend [Presentation Layer]
        A[Streamlit UI] --- OR --- B[HTML5 / Tailwind CSS + JS]
    end
    
    subgraph Backend [Logic & Math Layer]
        C[FastAPI / Flask Framework]
        D[NumPy - Matriks & Vektor]
        E[Sastrawi - Stemmer Indonesia]
        C --> D
        C --> E
    end
    
    subgraph Database [Data Layer]
        F[(SQLite / JSON File)]
    end

    A --> C
    B --> C
    C --> F
```

*   **Backend & Math Engine:** **Python (FastAPI)** + **NumPy**. FastAPI otomatis menyediakan Swagger UI yang mempermudah demonstrasi API ke dosen pengampu. NumPy digunakan untuk penanganan representasi array berdimensi tinggi.
*   **NLP Text Tokenizer:** **Sastrawi Library**. Esensial untuk ketepatan pemetaan kata dasar Bahasa Indonesia ke indeks komponen vektor.
*   **Frontend UI:** **Streamlit** (Sangat direkomendasikan jika ingin fokus ke data tanpa pusing menulis CSS) atau **Tailwind CSS via CDN + Vanilla JS** (Jika ingin tampilan web interaktif standar).
*   **Penyimpanan Data:** **JSON File** atau **SQLite**. Cukup menggunakan file statis karena jumlah entitas Hima bersifat tetap dan tidak membutuhkan beban performa enterprise.

---

## 7. Rencana Pengujian (Testing Plan)

```mermaid
graph LR
    G[Input Query] --> H{Kondisi Pengujian}
    H -->|Kata Identik| I[Similarity = 1.0 / 100%]
    H -->|Kata Berbeda Total| J[Similarity = 0.0 / 0%]
    H -->|Kata Berimbuhan| K[Stemming Terpemicu -> Berhasil Cocok]
```

1.  **Pengujian Ortogonal (Sudut 90°):** Input query dimasukkan dengan kosakata yang sama sekali tidak beririsan dengan profil Hima mana pun. *Ekspektasi:* Output similarity bernilai `0.0`.
2.  **Pengujian Kolinear/Identik (Sudut 0°):** Input query dibuat persis sama dengan teks deskripsi Hima tertentu. *Ekspektasi:* Output similarity bernilai `1.0` (Akurasi sempurna).
3.  **Pengujian Robustness Stemming:** Menginput kalimat bermakna sama namun menggunakan variasi imbuhan berlebih. *Ekspektasi:* Sistem berhasil memetakan kata ke indeks vektor dasar yang tepat melalui modul Sastrawi.


## 8. Wireframe

1. Screen Utama
+-----------------------------------------------------------------------------+
|  [Logo] KAMPUS WIJAYA ABADI                            Mata Kuliah: Algebro |
+-----------------------------------------------------------------------------+
|                                                                             |
|      SISTEM REKOMENDASI HIMPUNAN MAHASISWA (VECTOR SPACE MODEL ENGINE)      |
|      ------------------------------------------------------------------      |
|      Ceritakan minat, hobi, keahlian, atau fokus studi yang ingin Anda      |
|      alami selama masa perkuliahan di kampus ini.                           |
|                                                                             |
|      +---------------------------------------------------------------+      |
|      | Saya suka dengan pemrograman web, mendesain UI/UX di Figma,   |      |
|      | dan tertarik mempelajari manajemen basis data...              |      |
|      |                                                               |      |
|      +---------------------------------------------------------------+      |
|      | Batasan: Min. 50 Karakter                       (124/500)     |      |
|                                                                             |
|                                [ CARI HIMA ]                                |
|                                                                             |
+-----------------------------------------------------------------------------+

2. Hasil rekomendasi
+-----------------------------------------------------------------------------+
|  [Logo] KAMPUS WIJAYA ABADI                                     [ Kembali ] |
+-----------------------------------------------------------------------------+
|                                                                             |
|  HASIL REKOMENDASI UNTUK ANDA:                                              |
|                                                                             |
|  +-----------------------------------------------------------------------+  |
|  | #1 | HIMA SISTEM INFORMASI (HMSI)                     | Skor: 84.50%  |  |
|  |    -------------------------------------------------                  |  |
|  |    Fokus pada manajemen data, UI/UX, dan bisnis IT.                   |  |
|  |    [ Lihat Analisis Rumus ]                                           |  |
|  +-----------------------------------------------------------------------+  |
|                                                                             |
|  +-----------------------------------------------------------------------+  |
|  | #2 | HIMA TEKNIK INFORMATIKA (HMTI)                   | Skor: 62.10%  |  |
|  |    -------------------------------------------------                  |  |
|  |    Fokus pada pemrograman berat, jaringan, dan software engineering.  |  |
|  |    [ Lihat Analisis Rumus ]                                           |  |
|  +-----------------------------------------------------------------------+  |
|                                                                             |
+-----------------------------------------------------------------------------+

3. Detail Perhitungan (pop up)
+-----------------------------------------------------------------------------+
|  DETAIL PERHITUNGAN MATRIKS (VSM ENGINE)                                [X] |
+-----------------------------------------------------------------------------+
|                                                                             |
|  Dokumen Pembanding: Hima Sistem Informasi (HMSI)                           |
|                                                                             |
|  1. Irisan Kosakata (Token yang cocok setelah Preprocessing):               |
|     V = [desain, figma, data, pemrograman, bisnis]                          |
|                                                                             |
|  2. Vektor Query Mahasiswa (Q) : [1, 1, 1, 1, 0]                            |
|     Vektor Dokumen HMSI (D)    : [2, 1, 3, 1, 2]                            |
|                                                                             |
|  3. Substitusi Nilai ke Rumus Cosine Similarity:                            |
|                           (Q . D)                                           |
|     Sim(Q,D) = -----------------------------                                |
|                   ||Q||  x  ||D||                                           |
|                                                                             |
|                   (1*2 + 1*1 + 1*3 + 1*1 + 0*2)            7                |
|              = --------------------------------- = -----------------        |
|                 sqrt(4) x sqrt(4 + 1 + 9 + 1 + 4)    2 x sqrt(19)           |
|              = 0.8450                                                       |
|                                                                             |
|  NILAI AKHIR KEMIRIPAN: 84.50%                                              |
+-----------------------------------------------------------------------------+