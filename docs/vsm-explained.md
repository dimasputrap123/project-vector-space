# Penjelasan Lengkap: VSM Engine (`engine/vsm.py`)

> **Dokumen ini menjelaskan setiap fungsi di `vsm.py` secara mendetail dan mudah dipahami — dari konsep matematika, alur logika kode, hingga contoh numerik konkret.**

---

## Daftar Isi

1. [Konsep Dasar: Apa itu Vector Space Model?](#1-konsep-dasar-apa-itu-vector-space-model)
2. [Gambaran Besar Pipeline](#2-gambaran-besar-pipeline)
3. [Fungsi 1: `build_vocabulary`](#3-fungsi-1-build_vocabulary)
4. [Fungsi 2: `term_frequency_vector`](#4-fungsi-2-term_frequency_vector)
5. [Fungsi 3: `dot_product`](#5-fungsi-3-dot_product)
6. [Fungsi 4: `vector_norm`](#6-fungsi-4-vector_norm)
7. [Fungsi 5: `cosine_similarity`](#7-fungsi-5-cosine_similarity)
8. [Fungsi 6: `compute_ranking` — Sang Orkestrator](#8-fungsi-6-compute_ranking--sang-orkestrator)
9. [Studi Kasus: Tracing Satu Query Lengkap](#9-studi-kasus-tracing-satu-query-lengkap)
10. [Mengapa Manual Loop? (Konteks Akademik)](#10-mengapa-manual-loop-konteks-akademik)

---

## 1. Konsep Dasar: Apa itu Vector Space Model?

### Analogi Sederhana

Bayangkan kamu punya **peta minat** 2 dimensi:

```
        desain ↑
               │  · HMSI (banyak desain, banyak data)
               │
               │    · Query mahasiswa (suka desain, suka web)
               │
               │       · HMTL (tidak ada desain, fokus listrik)
               └──────────────────────────→ web
```

Setiap dokumen (Hima) dan query (minat mahasiswa) adalah **satu titik** di peta ini. Semakin dekat dua titik, semakin mirip isinya.

**Masalah:** Teks tidak bisa langsung diplot sebagai titik. Perlu diubah jadi **angka** dulu — inilah yang disebut **vektor**.

### Definisi Formal

**Vector Space Model** adalah cara merepresentasikan dokumen teks sebagai vektor numerik dalam ruang berdimensi-*n*, dimana *n* = jumlah kata unik dalam seluruh koleksi dokumen (korpus).

Setiap kata unik menjadi satu **sumbu / dimensi / axis**.

```
Korpus: "saya suka desain", "saya suka web"

Vocabulary V = [desain, suka, saya, web]   ← 4 dimensi
               sumbu-0  sumbu-1 sumbu-2 sumbu-3

Dokumen 1: "saya suka desain"  → vektor D₁ = [1, 1, 1, 0]
Dokumen 2: "saya suka web"     → vektor D₂ = [0, 1, 1, 1]
```

Sekarang kita bisa menghitung **kemiripan** dengan rumus **Cosine Similarity** — yaitu kosinus sudut antara dua vektor.

---

## 2. Gambaran Besar Pipeline

```mermaid
flowchart TD
    A["Query Text<br/>+<br/>7 Hima Docs"] --> B["build_vocabulary()<br/>Kumpulkan semua kata unik → V"]

    B --> C["term_frequency_vector()<br/>Hitung berapa kali tiap kata muncul<br/>→ Q = [q1,q2,...], D = [d1,d2,...]"]

    C --> D["dot_product()<br/>Q·D = q1×d1 + q2×d2 + ..."]

    C --> E["vector_norm()<br/>‖Q‖ = √(q1²+q2²+...)<br/>‖D‖ = √(d1²+d2²+...)"]

    D --> F["cosine_similarity()<br/>Sim = (Q·D) / (‖Q‖ × ‖D‖)"]
    E --> F

    F --> G["compute_ranking()<br/>Ulangi untuk 7 Hima<br/>→ urutkan menurun<br/>→ attach breakdown"]
```

Ada **6 fungsi** di `vsm.py`. Lima fungsi pertama adalah operasi matematika murni. Fungsi terakhir (`compute_ranking`) adalah **orkestrator** yang memanggil kelima fungsi lainnya dalam urutan yang benar.

---

## 3. Fungsi 1: `build_vocabulary`

### Apa yang dilakukan?

Mengumpulkan semua **kata unik** dari seluruh dokumen (query + semua Hima), lalu mengurutkannya secara alfabetis.

### Kenapa perlu?

Vocabulary adalah **cetak biru** ruang vektor. Setiap kata dalam vocabulary menjadi satu posisi indeks tetap. Tanpa vocabulary yang konsisten, vektor dari dokumen berbeda tidak bisa dibandingkan karena posisi indeksnya akan berbeda-beda.

### Ilustrasi

```
Input:
  Doc A: ["web", "desain", "data"]
  Doc B: ["data", "web", "bisnis"]
  Doc C: ["desain", "bisnis"]

Proses:
  1. Kumpulkan semua token: {web, desain, data, data, web, bisnis, desain, bisnis}
  2. Ambil yang unik:          {web, desain, data, bisnis}
  3. Urutkan alfabetis:        [bisnis, data, desain, web]

Output:
  V = [bisnis, data, desain, web]
       indeks0 indeks1 indeks2 indeks3
```

### Kode dan penjelasan baris per baris

```python
def build_vocabulary(all_docs: list[list[str]]) -> list[str]:
    # Langkah 1: Siapkan set kosong untuk menampung kata unik
    vocab_set: set[str] = set()

    # Langkah 2: Loop setiap dokumen
    for doc_tokens in all_docs:
        # Langkah 3: Loop setiap kata dalam dokumen
        for token in doc_tokens:
            # Langkah 4: Masukkan ke set (otomatis hanya yang unik)
            vocab_set.add(token)

    # Langkah 5: Urutkan alfabetis agar indeks konsisten
    return sorted(vocab_set)
```

**Mengapa di-sort?** Karena dictionary/set di Python tidak menjamin urutan. Tanpa `sorted()`, setiap kali program dijalankan urutan vocabulary bisa berbeda → vektor yang dihasilkan juga berbeda → hasil tidak konsisten.

### Flowchart

```mermaid
flowchart TD
    A([INPUT: list of token-lists]) --> B["set kosong = {}"]
    B --> C{Loop tiap dokumen}
    C --> D{Loop tiap token dalam dokumen}
    D --> E["set.add(token)"]
    E --> D
    D -->|selesai| C
    C -->|selesai| F["sorted(set) → urut A-Z"]
    F --> G([RETURN: list kata unik terurut])
```

---

## 4. Fungsi 2: `term_frequency_vector`

### Apa yang dilakukan?

Menghitung **frekuensi kemunculan** setiap kata vocabulary dalam sebuah dokumen. Hasilnya adalah vektor integer sepanjang `len(vocabulary)`.

### Kenapa perlu?

Ini adalah proses **vektorisasi** — mengubah teks menjadi angka. Setiap posisi dalam vektor menjawab pertanyaan: *"Berapa kali kata vocabulary[i] muncul di dokumen ini?"*

### Ilustrasi numerik

```
Vocabulary V = [bisnis, data, desain, web]    ← 4 dimensi
                 idx0   idx1  idx2   idx3

Dokumen tokens: ["data", "desain", "data", "web", "desain"]

Hitung manual:
  V[0] = "bisnis" → muncul 0 kali → vec[0] = 0
  V[1] = "data"   → muncul 2 kali → vec[1] = 2
  V[2] = "desain" → muncul 2 kali → vec[2] = 2
  V[3] = "web"    → muncul 1 kali → vec[3] = 1

Output: [0, 2, 2, 1]
```

### Kode dan penjelasan

```python
def term_frequency_vector(tokens: list[str], vocabulary: list[str]) -> list[int]:
    # Langkah 1: Buat vektor nol sepanjang vocabulary
    vec = []
    for _ in range(len(vocabulary)):
        vec.append(0)
    # Sekarang vec = [0, 0, 0, 0]

    # Langkah 2: Untuk setiap token di dokumen...
    for token in tokens:
        # Langkah 3: Cari indeks token ini di vocabulary
        for i in range(len(vocabulary)):
            if vocabulary[i] == token:
                vec[i] += 1    # Tambah 1 di posisi yang cocok
                break          # Langsung keluar, lanjut token berikutnya

    return vec
```

**Mengapa nested loop?** Karena PRD FR-3 mewajibkan loop manual eksplisit. Kalau tidak, kita bisa pakai `collections.Counter` yang lebih efisien.

### Flowchart

```mermaid
flowchart TD
    A([INPUT: tokens, vocabulary]) --> B["vec = [0] × len(vocabulary)"]
    B --> C{Loop tiap token}
    C --> D["i = 0"]
    D --> E{"i < len(vocabulary)?"}
    E -->|ya| F{"vocabulary[i] == token?"}
    F -->|ya| G["vec[i] += 1"]
    G --> H[break → lanjut token berikutnya]
    F -->|tidak| I["i += 1"]
    I --> E
    H --> C
    C -->|selesai| J([RETURN: vec])
```

---

## 5. Fungsi 3: `dot_product`

### Apa yang dilakukan?

Menghitung **dot product** (perkalian titik) antara dua vektor: jumlah dari hasil kali elemen-elemen yang bersesuaian.

### Rumus matematika

$$Q \cdot D = \sum_{i=1}^{n} q_i \times d_i = q_1 d_1 + q_2 d_2 + \cdots + q_n d_n$$

### Kenapa perlu?

Dot product adalah **pembilang** (numerator) dalam rumus Cosine Similarity. Nilainya besar jika kedua vektor memiliki nilai besar di dimensi yang sama → artinya query dan dokumen banyak mengandung kata yang sama.

### Ilustrasi numerik

```
Q = [1, 0, 2, 1]    (query: 1×"bisnis", 0×"data", 2×"desain", 1×"web")
D = [0, 3, 1, 2]    (dokumen: 0×"bisnis", 3×"data", 1×"desain", 2×"web")

Dot Product = (1×0) + (0×3) + (2×1) + (1×2)
            =   0    +   0    +   2    +   2
            = 4.0
```

**Interpretasi:** Skor 4.0 menunjukkan ada sedikit tumpang tindih — query dan dokumen berbagi kata "desain" (2×1=2) dan "web" (1×2=2), tapi tidak berbagi "bisnis" dan "data".

### Kode dan penjelasan

```python
def dot_product(vec_a: list, vec_b: list) -> float:
    total = 0.0
    n = len(vec_a)
    # Loop dari indeks 0 sampai n-1
    for i in range(n):
        total += vec_a[i] * vec_b[i]
        #     ↑↑↑ inilah "q_i × d_i" — eksplisit per elemen
    return total
```

**Perhatikan:** Tidak ada `sum()`, tidak ada `zip()`, tidak ada `numpy.dot()`. Murni `for i in range(n)` — ini sengaja untuk memenuhi syarat penilaian akademik (PRD FR-3).

### Flowchart

```mermaid
flowchart TD
    A([INPUT: vec_a, vec_b]) --> B["total = 0.0<br/>n = len(vec_a)"]
    B --> C["i = 0"]
    C --> D{"i < n?"}
    D -->|ya| E["total += vec_a[i] × vec_b[i]"]
    E --> F["i += 1"]
    F --> D
    D -->|tidak| G([RETURN: total])
```

---

## 6. Fungsi 4: `vector_norm`

### Apa yang dilakukan?

Menghitung **norma / magnitude / panjang** sebuah vektor — yaitu jarak dari titik origin (0,0,...,0) ke titik vektor tersebut dalam ruang berdimensi-*n*.

### Rumus matematika

$$\|Q\| = \sqrt{\sum_{i=1}^{n} q_i^2} = \sqrt{q_1^2 + q_2^2 + \cdots + q_n^2}$$

### Kenapa perlu?

Norma adalah **penyebut** (denominator) dalam rumus Cosine Similarity. Fungsinya untuk **menormalisasi** panjang vektor — sehingga kita mengukur kemiripan *arah*, bukan *panjang* vektor.

Dua dokumen dengan kata yang sama tapi panjang berbeda (satu pendek, satu panjang) akan memiliki arah yang sama → cosine = 1.0 meskipun magnitude-nya berbeda.

### Ilustrasi numerik

```
Q = [1, 0, 2, 1]

‖Q‖ = √(1² + 0² + 2² + 1²)
    = √(1 + 0 + 4 + 1)
    = √6
    = 2.4495
```

**Dalam ruang 2D klasik:** Vektor (3, 4) → ‖v‖ = √(9+16) = √25 = 5. Ini teorema Pythagoras.

### Kode dan penjelasan

```python
def vector_norm(vec: list) -> float:
    sum_squares = 0.0
    # Loop manual: jumlahkan kuadrat setiap elemen
    for i in range(len(vec)):
        sum_squares += vec[i] * vec[i]
        #             ↑↑↑ q_i² — kuadrat elemen ke-i
    # Akar kuadrat dari total
    return math.sqrt(sum_squares)
```

### Flowchart

```mermaid
flowchart TD
    A([INPUT: vec]) --> B["sum_squares = 0.0"]
    B --> C["i = 0"]
    C --> D{"i < len(vec)?"}
    D -->|ya| E["sum_squares += vec[i]²"]
    E --> F["i += 1"]
    F --> D
    D -->|tidak| G["math.sqrt(sum_squares)"]
    G --> H([RETURN: norma])
```

---

## 7. Fungsi 5: `cosine_similarity`

### Apa yang dilakukan?

Menghitung **Cosine Similarity** — nilai kosinus sudut antara vektor query dan vektor dokumen.

### Rumus matematika

$$\text{Sim}(Q, D) = \frac{Q \cdot D}{\|Q\| \times \|D\|}$$

### Kenapa perlu?

Inilah **output utama** dari seluruh engine. Cosine Similarity mengukur **kemiripan arah** dua vektor:
- **1.0** = arah persis sama (sudut 0°) → dokumen sempurna cocok
- **0.0** = arah tegak lurus (sudut 90°) → tidak ada hubungan sama sekali
- **Di antaranya** = kemiripan parsial

### Mengapa cosine, bukan Euclidean distance?

Karena panjang dokumen berbeda-beda. Dokumen Hima yang panjang (banyak kata) akan menghasilkan vektor dengan magnitude besar, tapi *arah*-nya mungkin sama dengan query pendek. Cosine menormalisasi panjang sehingga kita hanya membandingkan **proporsi kata**, bukan jumlah absolut.

### Ilustrasi numerik

```
Q = [1, 0, 2]     D = [0, 3, 1]

Langkah 1: dot_product
  Q·D = (1×0) + (0×3) + (2×1) = 2.0

Langkah 2: vector_norm
  ‖Q‖ = √(1+0+4) = √5 = 2.236
  ‖D‖ = √(0+9+1) = √10 = 3.162

Langkah 3: cosine
  Sim = 2.0 / (2.236 × 3.162)
      = 2.0 / 7.071
      = 0.283
```

**Interpretasi:** 28.3% kemiripan — query dan dokumen berbagi sedikit kata.

### Kode dan penjelasan

```python
def cosine_similarity(vec_q: list[int], vec_d: list[int]) -> float:
    # Langkah 1: Hitung pembilang (dot product)
    dot = dot_product(vec_q, vec_d)

    # Langkah 2: Hitung penyebut (norma × norma)
    norm_q = vector_norm(vec_q)
    norm_d = vector_norm(vec_d)

    # Langkah 3: Zero-norm guard
    # Jika query hanya berisi stopwords → vec_q = [0,0,...,0] → norm = 0
    # Tanpa guard ini, akan terjadi ZeroDivisionError
    if norm_q == 0.0 or norm_d == 0.0:
        return 0.0

    # Langkah 4: Rumus cosine
    return dot / (norm_q * norm_d)
```

### Flowchart

```mermaid
flowchart TD
    A([INPUT: vec_q, vec_d]) --> B["dot = dot_product(q,d)"]
    B --> C["norm_q = vector_norm(q)"]
    C --> D["norm_d = vector_norm(d)"]
    D --> E{"norm_q == 0 ATAU<br/>norm_d == 0 ?"}
    E -->|ya| F([RETURN: 0.0<br/>Zero-norm guard])
    E -->|tidak| G["result = dot / (norm_q × norm_d)"]
    G --> H([RETURN: result])
```

---

## 8. Fungsi 6: `compute_ranking` — Sang Orkestrator

### Apa yang dilakukan?

Fungsi ini adalah **konduktor** yang memanggil semua fungsi di atas dalam urutan yang benar untuk menghasilkan rekomendasi lengkap.

### Alur eksekusi langkah demi langkah

```
INPUT:  query_text = "saya suka desain web"
        hima_docs  = [HMSI, HMTI, HMM, ...]  (7 Hima)
        stopwords  = {"saya", "dan", "di", ...}

┌─────────────────────────────────────────────────────────────┐
│ LANGKAH 1: Preprocessing Query                              │
│   query_tokens = preprocess(query_text, stopwords)          │
│   "saya suka desain web" → ["suka", "desain", "web"]       │
├─────────────────────────────────────────────────────────────┤
│ LANGKAH 2: Preprocessing Setiap Hima                        │
│   Untuk setiap Hima:                                        │
│     combined = full_profile + visi_misi + program_kerja     │
│     doc_tokens = preprocess(combined, stopwords)            │
│   Output: doc_tokens_list = [token_HMSI, token_HMTI, ...]  │
├─────────────────────────────────────────────────────────────┤
│ LANGKAH 3: Build Vocabulary                                 │
│   all = [query_tokens] + doc_tokens_list                    │
│   vocabulary = build_vocabulary(all)                        │
│   → ["desain", "suka", "web", ...] (diurutkan)              │
├─────────────────────────────────────────────────────────────┤
│ LANGKAH 4: Vectorize Query                                  │
│   vec_q = term_frequency_vector(query_tokens, vocabulary)   │
│   → [1, 1, 1, 0, 0, ...]                                   │
├─────────────────────────────────────────────────────────────┤
│ LANGKAH 5: Vectorize Setiap Hima + Hitung Cosine            │
│   Untuk setiap doc_tokens:                                  │
│     vec_d = term_frequency_vector(doc_tokens, vocabulary)   │
│     dot   = dot_product(vec_q, vec_d)                       │
│     normQ = vector_norm(vec_q)                              │
│     normD = vector_norm(vec_d)                              │
│     score = dot / (normQ × normD)    ← cosine similarity    │
│     Simpan: {id, name, desc, score, breakdown}              │
├─────────────────────────────────────────────────────────────┤
│ LANGKAH 6: Build Display Vectors                            │
│   Untuk setiap hasil, kita hanya simpan indeks vocabulary   │
│   yang nilai Q atau D-nya > 0 (supaya tidak terlalu panjang │
│   saat ditampilkan di UI)                                   │
├─────────────────────────────────────────────────────────────┤
│ LANGKAH 7: Sort & Return                                    │
│   results.sort(key=score, reverse=True) — tertinggi dulu    │
│   RETURN: list 7 hasil terurut                              │
└─────────────────────────────────────────────────────────────┘
```

### Diagram orkestrasi lengkap

```mermaid
flowchart TD
    A([INPUT]) --> B["preprocess(query)"]
    B --> C{Loop 7 Hima}
    C --> D["preprocess(combined_text)"]
    D --> E["Simpan doc_tokens"]
    E --> C
    C -->|selesai| F["build_vocabulary()"]
    F --> G["vec_q = term_frequency_vector(query)"]

    G --> H{Loop 7 doc_tokens}
    H --> I["vec_d = term_frequency_vector(doc)"]
    I --> J["dot = dot_product(vec_q, vec_d)"]
    J --> K["normQ = vector_norm(vec_q)<br/>normD = vector_norm(vec_d)"]
    K --> L{normQ==0 or normD==0?}
    L -->|ya| M[score = 0.0]
    L -->|tidak| N["score = dot/(normQ × normD)"]
    M --> O["Buat breakdown dict"]
    N --> O
    O --> P["results.append(result)"]
    P --> H

    H -->|selesai| Q["results.sort(reverse=True)"]
    Q --> R([RETURN: ranked results])
```

### Struktur data output

Setiap elemen dalam list hasil adalah dictionary:

```python
{
    "id": "hmsi",
    "name": "HIMA SISTEM INFORMASI (HMSI)",
    "description": "Fokus pada manajemen data, UI/UX, dan bisnis IT.",
    "score": 0.2914,           # ← cosine similarity (0.0 - 1.0)

    "breakdown": {             # ← untuk ditampilkan di UI expander
        "vocab": ["basis", "data", "desain", "figma", "manajemen", ...],
        "vec_q": [1, 1, 1, 1, 1, ...],          # TF query
        "vec_d": [3, 4, 3, 1, 3, ...],          # TF dokumen
        "dot_product": 16.0,                     # Q·D
        "norm_q": 3.32,                          # ‖Q‖
        "norm_d": 16.55,                         # ‖D‖
        "cosine": 0.2914,                        # skor akhir
    }
}
```

---

## 9. Studi Kasus: Tracing Satu Query Lengkap

Mari kita trace **satu query nyata** dari awal sampai akhir. Gunakan data yang disederhanakan supaya mudah diikuti.

### Data

**Query Mahasiswa:**
> "saya suka desain web dan data"

**2 Hima (disederhanakan):**

| Hima | full_profile |
|---|---|
| HMSI | "fokus pada desain data dan sistem informasi" |
| HMTL | "fokus pada listrik dan energi terbarukan" |

### Step 1: Preprocessing

```
Query: "saya suka desain web dan data"
  → case_fold: "saya suka desain web dan data"
  → tokenize: ["saya", "suka", "desain", "web", "dan", "data"]
  → remove_stopwords: ["suka", "desain", "web", "data"]
       (stopwords = {"saya", "dan"})
  → stem: ["suka", "desain", "web", "data"]
  → query_tokens = ["suka", "desain", "web", "data"]

HMSI: "fokus pada desain data dan sistem informasi"
  → ... → doc_tokens[0] = ["fokus", "desain", "data", "sistem", "informasi"]

HMTL: "fokus pada listrik dan energi terbarukan"
  → ... → doc_tokens[1] = ["fokus", "listrik", "energi", "terbarukan"]
```

### Step 2: Build Vocabulary

```
all_tokens = query_tokens + doc_tokens[0] + doc_tokens[1]
           = ["suka","desain","web","data"] + ["fokus","desain","data","sistem","informasi"]
             + ["fokus","listrik","energi","terbarukan"]

Unique + sorted:
  V = [data, desain, energi, fokus, informasi, listrik, sistem, suka, terbarukan, web]
       0      1       2      3        4         5       6      7        8        9
```

### Step 3: Vectorize Query

```
query_tokens = ["suka", "desain", "web", "data"]

Cek satu per satu:
  V[0]="data"       → muncul 1× di query → vec[0]=1
  V[1]="desain"     → muncul 1×          → vec[1]=1
  V[2]="energi"     → muncul 0×          → vec[2]=0
  V[3]="fokus"      → muncul 0×          → vec[3]=0
  V[4]="informasi"  → muncul 0×          → vec[4]=0
  V[5]="listrik"    → muncul 0×          → vec[5]=0
  V[6]="sistem"     → muncul 0×          → vec[6]=0
  V[7]="suka"       → muncul 1×          → vec[7]=1
  V[8]="terbarukan" → muncul 0×          → vec[8]=0
  V[9]="web"        → muncul 1×          → vec[9]=1

Q = [1, 1, 0, 0, 0, 0, 0, 1, 0, 1]    ← 10 dimensi
```

### Step 4: Vectorize HMSI

```
doc_tokens = ["fokus", "desain", "data", "sistem", "informasi"]

D₁ = [1, 1, 0, 1, 1, 0, 1, 0, 0, 0]
      ↑  ↑     ↑  ↑     ↑
    data desain fokus info  sistem
```

### Step 5: Vectorize HMTL

```
doc_tokens = ["fokus", "listrik", "energi", "terbarukan"]

D₂ = [0, 0, 1, 1, 0, 1, 0, 0, 1, 0]
                ↑  ↑     ↑        ↑
             energi fokus listrik terbarukan
```

### Step 6: Cosine Similarity Q vs HMSI

```
Q  = [1, 1, 0, 0, 0, 0, 0, 1, 0, 1]
D₁ = [1, 1, 0, 1, 1, 0, 1, 0, 0, 0]

Dot Product Q·D₁:
  = (1×1) + (1×1) + (0×0) + (0×1) + (0×1) + (0×0) + (0×1) + (1×0) + (0×0) + (1×0)
  =   1    +   1    +   0    +   0    +   0    +   0    +   0    +   0    +   0    +   0
  = 2.0                         ↑                    ↑
                            "data" cocok        "desain" cocok

Norm Q  = √(1²+1²+0²+0²+0²+0²+0²+1²+0²+1²) = √(1+1+0+0+0+0+0+1+0+1) = √4 = 2.0
Norm D₁ = √(1²+1²+0²+1²+1²+0²+1²+0²+0²+0²) = √(1+1+0+1+1+0+1+0+0+0) = √5 = 2.236

Cosine = 2.0 / (2.0 × 2.236)
       = 2.0 / 4.472
       = 0.447
       = 44.7% 🟠 kecocokan sedang
```

### Step 7: Cosine Similarity Q vs HMTL

```
Q  = [1, 1, 0, 0, 0, 0, 0, 1, 0, 1]
D₂ = [0, 0, 1, 1, 0, 1, 0, 0, 1, 0]

Dot Product Q·D₂:
  = (1×0) + (1×0) + (0×1) + (0×1) + (0×0) + (0×1) + (0×0) + (1×0) + (0×1) + (1×0)
  =   0    +   0    +   0    +   0    +   0    +   0    +   0    +   0    +   0    +   0
  = 0.0                         ↑                      ↑
                          tidak ada kata       tidak ada kata
                          yang beririsan       yang beririsan

Cosine = 0.0 / (...) = 0.0 = 0.0% 🔴 tidak cocok
```

### Step 8: Ranking

```
#1  HMSI  —  44.7%  🟠
#2  HMTL  —   0.0%  🔴
```

---

## 10. Mengapa Manual Loop? (Konteks Akademik)

PRD FR-3 mewajibkan:

> *"Fungsi operasi Dot Product dan Vector Norm wajib ditulis secara eksplisit (eksekusi manual array) untuk keperluan penilaian akademik."*

### Perbandingan: Manual vs Library

**Dengan NumPy (tidak dipakai):**
```python
import numpy as np
dot = np.dot(q, d)          # 1 baris, black box
norm_q = np.linalg.norm(q)  # 1 baris, black box
```

**Dengan manual loop (yang dipakai):**
```python
def dot_product(vec_a, vec_b):
    total = 0.0
    for i in range(len(vec_a)):       # <-- setiap perkalian terlihat
        total += vec_a[i] * vec_b[i]  # <-- eksplisit
    return total

def vector_norm(vec):
    sum_squares = 0.0
    for i in range(len(vec)):         # <-- setiap kuadrat terlihat
        sum_squares += vec[i] * vec[i]
    return math.sqrt(sum_squares)
```

### Manfaat untuk penilaian

Dengan loop manual, dosen pengampu bisa:

1. **Menelusuri** setiap langkah komputasi — dari input → proses → output
2. **Memverifikasi** bahwa mahasiswa benar-benar memahami rumus, bukan sekadar memanggil library
3. **Menilai** kualitas implementasi: apakah loop-nya benar, apakah edge case ditangani, dsb.
4. **Membandingkan** hasil manual dengan output NumPy (harus sama) untuk memvalidasi

---

## Ringkasan: Enam Fungsi dalam Satu Pandangan

| # | Fungsi | Input | Output | Peran dalam Pipeline |
|---|---|---|---|---|
| 1 | `build_vocabulary` | List of token-lists | `[kata1, kata2, ...]` | Membuat cetak biru indeks vektor |
| 2 | `term_frequency_vector` | Tokens + Vocabulary | `[2, 1, 0, ...]` | Mengubah teks → vektor angka |
| 3 | `dot_product` | vec_a, vec_b | `float` | Pembilang Cosine Similarity |
| 4 | `vector_norm` | vec | `float` | Penyebut Cosine Similarity |
| 5 | `cosine_similarity` | vec_q, vec_d | `float 0.0–1.0` | Skor kemiripan akhir |
| 6 | `compute_ranking` | query text, hima list, stopwords | `[{name, score, breakdown}, ...]` | Orkestrator: jalankan 1–5 untuk semua Hima |

---

> **Kunci pemahaman:** Vector Space Model hanyalah cara untuk **mengubah teks menjadi titik di ruang berdimensi tinggi**, lalu mengukur **sudut antar titik** sebagai skor kemiripan. Seluruh kompleksitas di `vsm.py` berasal dari dua operasi: (1) membangun ruang (vocabulary + TF vectorizer) dan (2) mengukur sudut (dot product + norm + cosine).
