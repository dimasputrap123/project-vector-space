# Dokumen Teknis — VSM Recommendation Engine

> **Proyek:** Implementasi Model Ruang Vektor (VSM) dalam Pengenalan Himpunan Mahasiswa
> **Studi Kasus:** Kampus Wijaya Abadi
> **Versi:** 1.0.0

---

## Daftar Isi

1. [Arsitektur Sistem](#1-arsitektur-sistem)
2. [Module: `engine/config.py`](#2-module-engineconfigpy)
3. [Module: `engine/preprocessing.py`](#3-module-enginepreprocessingpy)
4. [Module: `engine/vsm.py`](#4-module-enginevsmpy)
5. [Module: `app.py` (Streamlit UI)](#5-module-apppy-streamlit-ui)
6. [Data Flow Diagram](#6-data-flow-diagram)
7. [Sequence Diagram](#7-sequence-diagram)
8. [Ilustrasi Ruang Vektor](#8-ilustrasi-ruang-vektor)

---

## 1. Arsitektur Sistem

```mermaid
graph TD
    subgraph User["👤 Mahasiswa Baru"]
        U[Input narasi minat]
    end

    subgraph UI["🖥️ Streamlit Frontend (app.py)"]
        A[Textarea + Validasi]
        B[Tampilan Hasil Ranking]
        C[Detail Breakdown Rumus]
        D[Session State Manager]
    end

    subgraph Engine["⚙️ VSM Engine"]
        direction TB
        E1[preprocessing.py<br/>NLP Pipeline]
        E2[config.py<br/>Loader & Konstanta]
        E3[vsm.py<br/>Vector Space Math]
    end

    subgraph Data["💾 Data Layer"]
        F1[(hima.json<br/>7 Profil Hima)]
        F2[(stopwords_id.txt<br/>98 Stopwords)]
    end

    U -->|"teks bebas"| A
    A -->|"valid?"| D
    D -->|"query text"| E1
    E2 -.->|"stopwords set"| E1
    E2 -.->|"hima list"| E3
    E1 -->|"token list"| E3
    F1 -.-> E2
    F2 -.-> E2
    E3 -->|"ranked results"| D
    D --> B
    B -->|"klik detail"| C
```

---

## 2. Module: `engine/config.py`

### 2.1 `load_stopwords(path) → set[str]`

```mermaid
flowchart TD
    A([INPUT: path str | None]) --> B{path diberikan?}
    B -->|ya| C[Gunakan path]
    B -->|tidak| D[Gunakan DEFAULT_STOPWORDS_PATH]
    C --> E{File exists?}
    D --> E
    E -->|tidak| F[Raise FileNotFoundError<br/>dengan pesan bantuan]
    E -->|ya| G[Buka file dengan encoding UTF-8]
    G --> H[Baca baris per baris]
    H --> I[Strip whitespace + lower-case<br/>Skip baris kosong & komentar #]
    I --> J{Set tidak kosong?}
    J -->|tidak| K[Raise ValueError]
    J -->|ya| L([RETURN: set stopwords])
```

### 2.2 `load_stopwords_safe(path) → set[str]`

```mermaid
flowchart TD
    A([INPUT: path str | None]) --> B[Panggil load_stopwords(path)]
    B --> C{Berhasil?}
    C -->|ya| D([RETURN: set stopwords])
    C -->|FileNotFoundError / ValueError| E[Emit RuntimeWarning<br/>dengan pesan konteks]
    E --> F([RETURN: set kosong ← fallback])
```

### 2.3 `load_hima_data(path) → list[dict]`

```mermaid
flowchart TD
    A([INPUT: path str | None]) --> B{path diberikan?}
    B -->|ya| C[Gunakan path]
    B -->|tidak| D[Gunakan DEFAULT_HIMA_PATH]
    C --> E{File exists?}
    D --> E
    E -->|tidak| F[Raise FileNotFoundError]
    E -->|ya| G[Buka file JSON + parse]
    G --> H{Valid list & tidak kosong?}
    H -->|tidak| I[Raise ValueError<br/>dengan path file]
    H -->|ya| J([RETURN: list of dict Hima])
```

---

## 3. Module: `engine/preprocessing.py`

### 3.1 `case_fold(text: str) → str`

```mermaid
flowchart TD
    A([INPUT: text str]) --> B[text.lower()]
    B --> C([RETURN: teks lowercase])
```

### 3.2 `tokenize(text: str) → list[str]`

```mermaid
flowchart TD
    A([INPUT: text str]) --> B[text.split — pisah berdasar whitespace]
    B --> C[Inisialisasi list kosong: result = &#91;&#93;]
    C --> D{Loop setiap raw token}
    D --> E[raw.translate — hapus semua<br/>karakter punctuation dari tepi]
    E --> F{cleaned token tidak kosong?}
    F -->|ya| G[result.append(cleaned)]
    F -->|tidak| H[Skip / discard]
    G --> D
    H --> D
    D -->|selesai| I([RETURN: result list])
```

### 3.3 `is_valid_input(text: str) → tuple[bool, str]`

```mermaid
flowchart TD
    A([INPUT: text str]) --> B[stripped = text.strip]
    B --> C{len(stripped) >= 50?}
    C -->|tidak| D([RETURN: False,<br/>'Minimal 50 karakter...'])
    C -->|ya| E[alpha_only = re.sub<br/>hapus semua non-huruf]
    E --> F{len(alpha_only) > 0?}
    F -->|tidak| G([RETURN: False,<br/>'Input harus mengandung kata...'])
    F -->|ya| H([RETURN: True, ''])
```

### 3.4 `remove_stopwords(tokens: list[str], stopwords: set[str]) → list[str]`

```mermaid
flowchart TD
    A([INPUT: tokens list, stopwords set]) --> B[Inisialisasi result = &#91;&#93;]
    B --> C{Loop setiap token dalam tokens}
    C --> D{token.lower() ada di stopwords?}
    D -->|tidak| E[result.append(token)]
    D -->|ya| F[Skip token]
    E --> C
    F --> C
    C -->|selesai| G([RETURN: result list])
```

### 3.5 `stem_tokens(tokens: list[str]) → list[str]`

```mermaid
flowchart TD
    A([INPUT: tokens list]) --> B[Panggil _get_stemmer]
    B --> C{Stemmer tersedia?}
    C -->|tidak| D([RETURN: list tokens<br/>tanpa perubahan])
    C -->|ya| E[Inisialisasi stemmed = &#91;&#93;]
    E --> F{Loop setiap token}
    F --> G[stemmer.stem(token)]
    G --> H{Berhasil?}
    H -->|ya| I[stemmed.append(root)]
    H -->|Exception| J[stemmed.append(token asli)]
    I --> F
    J --> F
    F -->|selesai| K([RETURN: stemmed list])
```

### 3.6 `preprocess(text: str, stopwords: set[str]) → list[str]`

```mermaid
flowchart LR
    A[INPUT: raw text] --> B["case_fold()<br/>→ lowercase"]
    B --> C["tokenize()<br/>→ list token"]
    C --> D["remove_stopwords()<br/>→ filter stopword"]
    D --> E["stem_tokens()<br/>→ kata dasar"]
    E --> F[RETURN: list token root]
```

---

## 4. Module: `engine/vsm.py`

### 4.1 `build_vocabulary(all_docs: list[list[str]]) → list[str]`

```mermaid
flowchart TD
    A([INPUT: all_docs — list of token-lists]) --> B[Inisialisasi vocab_set = set kosong]
    B --> C{Loop doc_tokens dalam all_docs}
    C --> D{Loop token dalam doc_tokens}
    D --> E[vocab_set.add(token)]
    E --> D
    D -->|selesai per doc| C
    C -->|selesai semua doc| F[sorted(vocab_set) — urut alfabetis]
    F --> G([RETURN: list kosakata terurut])
```

### 4.2 `term_frequency_vector(tokens: list[str], vocabulary: list[str]) → list[int]`

```mermaid
flowchart TD
    A([INPUT: tokens, vocabulary]) --> B[Buat vec = &#91;0&#93; × len(vocabulary)]
    B --> C{Loop setiap token dalam tokens}
    C --> D{Loop i dari 0..len(vocabulary)-1}
    D --> E{vocabulary&#91;i&#93; == token?}
    E -->|ya| F["vec&#91;i&#93; += 1"]
    F --> G[break — lanjut token berikut]
    E -->|tidak| D
    D -->|token tidak ditemukan| C
    G --> C
    C -->|selesai semua token| H([RETURN: vec — list int TF])
```

### 4.3 `dot_product(vec_a: list, vec_b: list) → float`

```mermaid
flowchart TD
    A([INPUT: vec_a, vec_b]) --> B[total = 0.0]
    B --> C[ n = len(vec_a) ]
    C --> D{Loop i dari 0 ke n-1}
    D --> E["total += vec_a&#91;i&#93; × vec_b&#91;i&#93;"]
    E --> D
    D -->|selesai| F([RETURN: total — float])
```

### 4.4 `vector_norm(vec: list) → float`

```mermaid
flowchart TD
    A([INPUT: vec]) --> B[sum_squares = 0.0]
    B --> C{Loop i dari 0 ke len(vec)-1}
    C --> D["sum_squares += vec&#91;i&#93; × vec&#91;i&#93;"]
    D --> C
    C -->|selesai| E["math.sqrt(sum_squares)"]
    E --> F([RETURN: norma — float])
```

### 4.5 `cosine_similarity(vec_q: list[int], vec_d: list[int]) → float`

```mermaid
flowchart TD
    A([INPUT: vec_q, vec_d]) --> B["dot = dot_product(vec_q, vec_d)"]
    B --> C["norm_q = vector_norm(vec_q)"]
    C --> D["norm_d = vector_norm(vec_d)"]
    D --> E{"norm_q == 0 OR norm_d == 0?"}
    E -->|ya| F([RETURN: 0.0 — zero-norm guard])
    E -->|tidak| G["result = dot / (norm_q × norm_d)"]
    G --> H([RETURN: result — float 0.0..1.0])
```

### 4.6 `compute_ranking(query_text, hima_docs, stopwords) → list[dict]`

```mermaid
flowchart TD
    A([INPUT: query_text, hima_docs, stopwords]) --> B["query_tokens = preprocess(query_text)"]

    B --> C{Loop setiap hima dalam hima_docs}
    C --> D["combined = full_profile + ' ' + visi_misi + ' ' + program_kerja"]
    D --> E["doc_tokens = preprocess(combined)"]
    E --> F[Simpan ke doc_tokens_list]
    F --> C

    C -->|selesai| G["vocabulary = build_vocabulary(&#91;query_tokens&#93; + doc_tokens_list)"]
    G --> H["vec_q = term_frequency_vector(query_tokens, vocabulary)"]

    H --> I{Loop setiap doc_tokens + index}
    I --> J["vec_d = term_frequency_vector(doc_tokens, vocabulary)"]
    J --> K["dot = dot_product(vec_q, vec_d)"]
    K --> L["norm_q = vector_norm(vec_q)"]
    L --> M["norm_d = vector_norm(vec_d)"]
    M --> N{norm_q==0 OR norm_d==0?}
    N -->|ya| O[score = 0.0]
    N -->|tidak| P["score = dot / (norm_q × norm_d)"]
    O --> Q
    P --> Q[Buat display vectors — hanya indeks yg >0]

    Q --> R["results.append({<br/>  id, name, description,<br/>  score,<br/>  breakdown: {vocab, vec_q, vec_d,<br/>    dot_product, norm_q, norm_d, cosine}<br/>})"]

    R --> I
    I -->|selesai| S["results.sort(key=score, reverse=True)"]
    S --> T([RETURN: ranked results list])
```

---

## 5. Module: `app.py` (Streamlit UI)

### 5.1 Main Entry Point

```mermaid
flowchart TD
    A([START: streamlit run app.py]) --> B["st.set_page_config(title, layout='wide')"]
    B --> C{Load resources}
    C -->|sukses| D["Init session_state.page = 'input'"]
    C -->|gagal| E["st.error + st.stop()"]
    D --> F["_render_header() — branding"]
    F --> G{"session_state.page?"}
    G -->|"input"| H["_render_input_screen()"]
    G -->|"results"| I["_render_results_screen()"]
    H --> J([IDLE: menunggu user input])
    I --> K([IDLE: menampilkan hasil])
```

### 5.2 Input Screen Flow

```mermaid
flowchart TD
    A([Render input screen]) --> B[Tampilkan deskripsi + instruksi]
    B --> C["st.text_area — textarea input<br/>max 500 chars, placeholder"]
    C --> D[Tampilkan counter karakter real-time<br/>hijau jika ≥50, abu jika <50]
    D --> E{User klik 'CARI HIMA'?}
    E -->|tidak| A
    E -->|ya| F["is_valid_input(query)"]
    F --> G{Valid?}
    G -->|tidak| H["st.error(msg)<br/>Tampilkan pesan error"]
    H --> A
    G -->|ya| I["st.spinner('Menghitung rekomendasi...')"]
    I --> J["results = compute_ranking(query, hima_docs, stopwords)"]
    J --> K["session_state.page = 'results'<br/>session_state.query = query<br/>session_state.results = results"]
    K --> L["st.rerun()"]
```

### 5.3 Results Screen Flow

```mermaid
flowchart TD
    A([Render results screen]) --> B[Tampilkan tombol '← KEMBALI']
    B --> C{Tekan KEMBALI?}
    C -->|ya| D["_reset_to_input()<br/>Hapus query & results dari state<br/>Set page = 'input'"]
    D --> E[Rerun → kembali ke input]
    C -->|tidak| F["Tampilkan heading 'HASIL REKOMENDASI UNTUK ANDA'"]
    F --> G{Semua score == 0.0?}
    G -->|ya| H["st.info — tidak ada kecocokan"]
    G -->|tidak| I{Loop setiap result<br/>rank = 1, 2, 3, ...}
    I --> J["st.container(border=True)<br/>Card layout"]
    J --> K[Tampilkan rank badge + nama Hima + skor %]
    K --> L["st.progress(score)"]
    L --> M[Tampilkan deskripsi singkat]
    M --> N{User klik expander<br/>'📐 Lihat Analisis Rumus'?}
    N -->|ya| O["_render_breakdown()"]
    N -->|tidak| I
    O --> I
    I -->|selesai| P[Tampilkan legend warna]
```

### 5.4 Formula Breakdown Renderer

```mermaid
flowchart TD
    A([INPUT: breakdown dict + hima_name]) --> B["Tampilkan nama Hima pembanding"]

    B --> C["1. Irisan Kosakata<br/>st.code('V = &#91;...&#93;')"]

    C --> D["2. Vektor Q dan D<br/>Dua kolom side-by-side<br/>st.code('Q = &#91;...&#93;')<br/>st.code('D = &#91;...&#93;')"]

    D --> E["3. Dot Product term-by-term<br/>st.latex('Q·D = (q1×d1)+(q2×d2)+... = total')"]

    E --> F["4. Panjang Vektor<br/>st.latex('‖Q‖ = ...')<br/>st.latex('‖D‖ = ...')"]

    F --> G["5. Substitusi Penuh<br/>st.latex('Sim = dot/(‖Q‖×‖D‖)')"]

    G --> H["6. Nilai Akhir<br/>Persentase besar di tengah<br/>warna biru"]
```

---

## 6. Data Flow Diagram

```mermaid
flowchart LR
    subgraph "1️⃣ Input"
        A["Raw Query Text<br/>'Saya suka pemrograman web...'"]
    end

    subgraph "2️⃣ Preprocessing"
        B1["case_fold<br/>→ lowercase"]
        B2["tokenize<br/>→ list kata"]
        B3["remove_stopwords<br/>→ hapus 'saya','dan','di'..."]
        B4["stem_tokens<br/>→ kata dasar (Sastrawi)"]
    end

    subgraph "3️⃣ Vectorization"
        C1["Kumpulkan semua token<br/>query + 7 Hima docs"]
        C2["build_vocabulary<br/>→ &#91;desain, data, web, ...&#93;"]
        C3["term_frequency_vector<br/>→ Q = &#91;1, 1, 0, ...&#93;<br/>→ D = &#91;2, 1, 3, ...&#93;"]
    end

    subgraph "4️⃣ Cosine Similarity"
        D1["dot_product<br/>Σ q_i × d_i"]
        D2["vector_norm<br/>√Σ q_i², √Σ d_i²"]
        D3["cosine = dot/(normQ×normD)"]
    end

    subgraph "5️⃣ Output"
        E1["Ranking descending"]
        E2["Score 0.0 — 1.0"]
        E3["Formula breakdown"]
    end

    A --> B1 --> B2 --> B3 --> B4
    B4 --> C1
    C1 --> C2 --> C3
    C3 --> D1
    C3 --> D2
    D1 --> D3
    D2 --> D3
    D3 --> E1 --> E2 --> E3
```

---

## 7. Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor M as Mahasiswa Baru
    participant UI as Streamlit Frontend
    participant PP as Preprocessing Module
    participant VSM as VSM Engine
    participant DATA as Data (JSON/TXT)

    M->>UI: Input narasi minat (textarea)
    UI->>UI: is_valid_input(query)
    alt Tidak valid
        UI-->>M: st.error — pesan validasi
    else Valid
        UI->>PP: preprocess(query, stopwords)
        PP->>PP: case_fold → tokenize
        PP->>DATA: load stopwords
        DATA-->>PP: set stopwords
        PP->>PP: remove_stopwords → stem_tokens
        PP-->>VSM: query_tokens (list root words)

        VSM->>DATA: load hima.json
        DATA-->>VSM: list of 7 Hima profiles

        loop Setiap Hima
            VSM->>PP: preprocess(combined_hima_text)
            PP-->>VSM: doc_tokens
        end

        VSM->>VSM: build_vocabulary(all_tokens)
        VSM->>VSM: term_frequency_vector(query)
        loop Setiap Hima
            VSM->>VSM: term_frequency_vector(doc)
            VSM->>VSM: dot_product(Q, D)
            VSM->>VSM: vector_norm(Q), vector_norm(D)
            VSM->>VSM: cosine_similarity
        end

        VSM->>VSM: sort descending
        VSM-->>UI: ranked results + breakdown

        UI-->>M: Tampilkan kartu Hima terurut
        M->>UI: Klik "Lihat Analisis Rumus"
        UI-->>M: Tampilkan vektor, dot product, norma, formula
    end
```

---

## 8. Ilustrasi Ruang Vektor

### 8.1 Representasi 2D Sederhana

```mermaid
graph TD
    subgraph "Ruang Vektor 2D (disederhanakan)"
        direction LR
        Q["Query Q = (q₁, q₂)<br/>Minat: 'desain web'"]
        D1["Dokumen D₁ = (d₁, d₂)<br/>HMSI: 'desain data'"]
        D2["Dokumen D₂ = (d₁, d₂)<br/>HMTL: 'listrik energi'"]
    end

    subgraph "Interpretasi Geometris"
        G1["cos θ₁ ≈ 0.85<br/>→ 85% cocok (HMSI)"]
        G2["cos θ₂ ≈ 0.05<br/>→ 5% cocok (HMTL)"]
    end

    Q -->|"θ kecil → cos ≈ 1"| G1
    Q -->|"θ besar → cos ≈ 0"| G2
```

### 8.2 Proses Vektorisasi Teks → Angka

```mermaid
flowchart TD
    subgraph "Korpus Teks"
        TQ["Query: 'saya suka desain web'"]
        TD1["HMSI: 'fokus pada desain data'"]
        TD2["HMTL: 'fokus pada listrik energi'"]
    end

    subgraph "Preprocessing"
        PQ["→ 'suka', 'desain', 'web'"]
        PD1["→ 'fokus', 'desain', 'data'"]
        PD2["→ 'fokus', 'listrik', 'energi'"]
    end

    subgraph "Vocabulary V = [data, desain, energi, fokus, listrik, suka, web]"
        VQ["Q = [0, 1, 0, 0, 0, 1, 1]  ← 7 dimensi"]
        VD1["D₁ = [1, 1, 0, 1, 0, 0, 0]"]
        VD2["D₂ = [0, 0, 1, 1, 1, 0, 0]"]
    end

    subgraph "Cosine Similarity"
        CS1["Sim(Q, D₁) = (0+1+0+0+0+0+0)<br/>───────────────<br/>√3 × √3<br/>= 1/3 = 0.333"]
        CS2["Sim(Q, D₂) = (0+0+0+0+0+0+0)<br/>───────────────<br/>√3 × √3<br/>= 0.000"]
    end

    TQ --> PQ --> VQ
    TD1 --> PD1 --> VD1
    TD2 --> PD2 --> VD2
    VQ --> CS1
    VD1 --> CS1
    VQ --> CS2
    VD2 --> CS2
```

---

> **Catatan Akademik:** Semua operasi vektor (`dot_product`, `vector_norm`, `term_frequency_vector`) diimplementasikan dengan **loop `for` manual eksplisit** — tidak menggunakan `numpy.dot`, `numpy.linalg.norm`, atau `collections.Counter` — sesuai dengan persyaratan PRD FR-3 untuk keperluan penilaian mata kuliah Aljabar Linear & Matriks.
