# Implementation Planning

## 1. Architecture Decision

**Chosen approach: Streamlit monolithic app** (no separate frontend/backend).

| Consideration | Decision | Rationale |
|---|---|---|
| UI Framework | Streamlit | PRD's primary recommendation; zero CSS, built-in data display, ideal for academic demos |
| Backend | Embedded in Streamlit | Streamlit handles routing/server; math logic lives in imported modules |
| Math Library | NumPy | Efficient array ops, but **manual iteration** shown in detail modal for academic assessment |
| NLP | Sastrawi | Only production-grade Indonesian stemmer |
| Data Store | JSON file | Fixed set of Hima entities; no DB overhead needed |

---

## 2. File Structure

```
project-matriks/
├── prd.md                        # Product Requirements Document (given)
├── planning.md                   # This file
├── README.md                     # Project documentation for demo/presentation
├── requirements.txt              # Python dependencies
├── app.py                        # Streamlit entry point (UI + orchestration)
├── engine/
│   ├── __init__.py
│   ├── preprocessing.py          # Case folding → stopword removal → stemming
│   ├── vsm.py                    # Vocabulary builder, TF vectorizer, Cosine Similarity
│   └── config.py                 # Stopwords list, constants
├── data/
│   ├── hima.json                 # Hima profiles: name, description, visi-misi, program-kerja
│   └── stopwords_id.txt          # Indonesian stopwords corpus
└── tests/
    ├── __init__.py
    ├── test_preprocessing.py     # Unit tests for each preprocessing step
    └── test_vsm.py               # Orthogonal, identical, and stemming robustness tests
```

---

## 3. Data Flow

```
User types interest narrative (textarea)
        │
        ▼
┌─────────────────────────┐
│  1. Input Validation    │  min 50 chars, reject numbers-only / symbols-only
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  2. Text Preprocessing  │  Case folding → Stopword removal → Stemming (Sastrawi)
│     (preprocessing.py)  │  Output: list of root-word tokens
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  3. Vocabulary Builder  │  Union of all unique tokens from all Hima docs + query
│     (vsm.py)            │  Output: ordered vocabulary list V = [w1, w2, ..., wn]
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  4. TF Vectorization    │  Count term frequencies → build Q vector and D vectors
│     (vsm.py)            │  Output: Q = [q1..qn], each Di = [d1..dn]
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  5. Cosine Similarity   │  For each Di: Q·Di / (||Q|| × ||Di||)
│     (vsm.py)            │  Manual iteration for dot product & norm (academic req.)
│                         │  Output: float 0.0–1.0 per Hima
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  6. Rank & Display      │  Sort descending → cards with score %
│     (app.py)            │  Detail modal: show Q, D, dot product, norms, formula
└─────────────────────────┘
```

---

## 4. Component Specifications

### 4.1 `engine/preprocessing.py`
```
Functions:
  case_fold(text: str) → str
      Lowercase the entire string.

  remove_stopwords(tokens: list[str], stopwords: set[str]) → list[str]
      Filter out tokens present in the stopword set.

  stem_tokens(tokens: list[str]) → list[str]
      Apply Sastrawi stemmer to each token.

  preprocess(text: str, stopwords: set[str]) → list[str]
      Pipeline: case_fold → tokenize → remove_stopwords → stem_tokens.
      Returns list of root-word tokens.
```

### 4.2 `engine/vsm.py`
```
Functions:
  build_vocabulary(docs: list[list[str]]) → list[str]
      Collect unique tokens across all documents. Return sorted list.

  term_frequency_vector(tokens: list[str], vocabulary: list[str]) → list[int]
      Count frequency of each vocabulary word in tokens. Return list of ints.
      Uses manual loop (no collections.Counter for academic clarity).

  dot_product(vec_a: list[int|float], vec_b: list[int|float]) → float
      Manual iteration: sum(a[i] * b[i]). No numpy.dot allowed per PRD FR-3.

  vector_norm(vec: list[int|float]) → float
      Manual iteration: sqrt(sum(v[i]²)). Use math.sqrt, not numpy.

  cosine_similarity(vec_q: list[int], vec_d: list[int]) → float
      dot / (norm_q * norm_d). Guard against zero-norm → return 0.0.

  compute_ranking(query_tokens: list[str], hima_docs: list[dict]) → list[dict]
      Orchestrator: build vocab → vectorize query & all docs → compute
      cosine for each → attach breakdown dict → sort desc → return ranked list.
```

### 4.3 `app.py` — Streamlit Pages

**Page 1: Input Screen**
- University branding header
- Textarea (min 50 chars validated client-side)
- "CARI HIMA" submit button
- Validation: reject numbers-only / symbols-only input

**Page 2: Results Screen** (shown after submit)
- Ranked Hima cards, each showing:
  - Rank number, name, description snippet, percentage score
  - "Lihat Analisis Rumus" expander button
- Expander reveals:
  - Intersecting vocabulary tokens
  - Vector Q values
  - Vector D values
  - Dot product breakdown (term-by-term sum)
  - Norm Q, Norm D
  - Full formula substitution with final value

**State Management:**
- `st.session_state` holds query, ranked results, selected detail Hima

---

## 5. Hima Data Schema (`data/hima.json`)

```json
[
  {
    "id": "hmsi",
    "name": "HIMA SISTEM INFORMASI (HMSI)",
    "description": "Fokus pada manajemen data, UI/UX, dan bisnis IT.",
    "full_profile": "Himpunan Mahasiswa Sistem Informasi berfokus pada pengembangan...",
    "visi_misi": "Menjadi organisasi yang unggul dalam...",
    "program_kerja": "Pelatihan desain UI/UX, seminar basis data, workshop..."
  }
]
```

Each Hima's `full_profile`, `visi_misi`, and `program_kerja` are concatenated into one document string for vectorization.

---

## 6. Dependencies (`requirements.txt`)

```
streamlit>=1.28.0
numpy>=1.24.0
Sastrawi>=1.0.1
```

---

## 7. Testing Strategy

| Test ID | Scenario | Input | Expected |
|---|---|---|---|
| T-01 | Orthogonal (90°) | Query with zero vocabulary overlap | similarity = 0.0 |
| T-02 | Identical (0°) | Query = exact Hima description | similarity = 1.0 |
| T-03 | Stemming robustness | Same meaning, different affixes | tokens map to same root → high similarity |
| T-04 | Empty query | "" (empty string) | Validation rejects |
| T-05 | Numbers only | "12345 67890" | Validation rejects |
| T-06 | Short query | "< 50 characters" | Validation rejects |
| T-07 | Zero-norm guard | Query with only stopwords | Returns 0.0, no division error |

---

## 8. Implementation Phases

| Phase | Focus | Deliverables |
|---|---|---|
| **Phase 1** | Foundation | Project structure, dependencies, Hima JSON data, stopwords |
| **Phase 2** | Core Engine | preprocessing.py + vsm.py with all math functions |
| **Phase 3** | UI | app.py with input screen, results screen, detail expander |
| **Phase 4** | Testing | Unit tests for preprocessing, VSM, and edge cases |
| **Phase 5** | Polish | README, error handling, demo preparation |
