# Task Breakdown

> Status legend: `[ ]` pending · `[~]` in progress · `[x]` done

---

## Phase 1 — Project Foundation

### Task 1.1: Initialize project structure ✅
- [x] Create directory tree: `engine/`, `data/`, `tests/`
- [x] Create empty `__init__.py` files in `engine/` and `tests/`
- [x] Create `requirements.txt` with `streamlit`, `numpy`, `Sastrawi`
- [x] Create `venv/` virtual environment and install dependencies
- [x] Verify: all imports succeed (streamlit 1.58.0, numpy 2.5.0, Sastrawi OK)

### Task 1.2: Create Hima profile data ✅
- [x] Create `data/hima.json` with 7 Hima entries
- [x] Each entry: `id`, `name`, `description`, `full_profile`, `visi_misi`, `program_kerja`
- [x] Entries: HMSI, HMTI, HMM, HIMAKOM, HIMAKA, HMD, HMTL
- [x] Verify: JSON parses, 7 entries confirmed

### Task 1.3: Create Indonesian stopwords list ✅
- [x] Create `data/stopwords_id.txt` with 98 common Indonesian stopwords
- [x] One word per line
- [x] Verify: 98 words loaded

---

## Phase 2 — Core Engine

### Task 2.1: Implement `engine/config.py` ✅
- [x] Function `load_stopwords(path: str) → set[str]` — reads `stopwords_id.txt`, returns set
- [x] Constant `MIN_QUERY_LENGTH = 50`
- [x] Verify: `load_stopwords()` returns a set of 95 strings

### Task 2.2: Implement case folding + tokenizer ✅
- [x] Function `case_fold(text: str) → str` — lowercase the input
- [x] Function `tokenize(text: str) → list[str]` — split by whitespace, strip punctuation from edges
- [x] Function `is_valid_input(text: str) → tuple[bool, str]` — returns (is_valid, error_message)
- [x] Validation rules: ≥50 chars, not numbers-only, not symbols-only, contains at least some alphabetic
- [x] Verify: tested with short, numbers-only, and valid inputs

### Task 2.3: Implement stopword removal ✅
- [x] Function `remove_stopwords(tokens: list[str], stopwords: set[str]) → list[str]`
- [x] Filter out tokens that match any stopword (case-insensitive)
- [x] Verify: `remove_stopwords(['saya', 'suka', 'coding'], {'saya', 'dan'})` → `['suka', 'coding']`

### Task 2.4: Implement Sastrawi stemming ✅
- [x] Function `stem_tokens(tokens: list[str]) → list[str]`
- [x] Initialize `StemmerFactory().create_stemmer()` once (module-level)
- [x] Apply `stemmer.stem(token)` to each token with fallback on error
- [x] Verify: "mempelajari"→"ajar", "mendesain"→"desain"

### Task 2.5: Implement full preprocessing pipeline ✅
- [x] Function `preprocess(text: str, stopwords: set[str]) → list[str]`
- [x] Chain: case_fold → tokenize → remove_stopwords → stem_tokens
- [x] Return list of root-word tokens
- [x] Verify: "Saya sangat suka mempelajari pemrograman web" → `['suka', 'ajar', 'program', 'web']`

### Task 2.6: Implement vocabulary builder ✅
- [x] Function `build_vocabulary(all_docs: list[list[str]]) → list[str]`
- [x] Collect unique tokens across all document token-lists
- [x] Return sorted alphabetically (consistent ordering for vector indices)
- [x] Verify: `build_vocabulary([['a','b'], ['b','c']])` → `['a', 'b', 'c']`

### Task 2.7: Implement Term Frequency vectorizer ✅
- [x] Function `term_frequency_vector(tokens: list[str], vocabulary: list[str]) → list[int]`
- [x] **Use manual `for` loop** — no `collections.Counter` (academic requirement)
- [x] For each vocab word, count occurrences in tokens via nested loop
- [x] Verify: `term_frequency_vector(['a','a','b'], ['a','b','c'])` → `[2, 1, 0]`

### Task 2.8: Implement Dot Product (manual) ✅
- [x] Function `dot_product(vec_a: list, vec_b: list) → float`
- [x] **Explicit `for i in range(len(vec_a))` loop** — no `numpy.dot`, no `sum()` comprehension
- [x] Accumulate `vec_a[i] * vec_b[i]`
- [x] Verify: `dot_product([1,2,3],[4,5,6])` → `32.0`

### Task 2.9: Implement Vector Norm / Magnitude (manual) ✅
- [x] Function `vector_norm(vec: list) → float`
- [x] **Explicit manual loop**: sum of squares, then `math.sqrt()`
- [x] No `numpy.linalg.norm` allowed per PRD
- [x] Verify: `vector_norm([3, 4])` → `5.0`

### Task 2.10: Implement Cosine Similarity ✅
- [x] Function `cosine_similarity(vec_q: list[int], vec_d: list[int]) → float`
- [x] Compute `dot_product(q, d) / (vector_norm(q) * vector_norm(d))`
- [x] Handle zero-norm edge case: if either norm is 0, return `0.0`
- [x] Verify: orthogonal → 0.0, zero-norm guard → 0.0 (no division error)

### Task 2.11: Implement ranking orchestrator ✅
- [x] Function `compute_ranking(query_text, hima_docs, stopwords) → list[dict]`
- [x] Preprocess query → preprocess each Hima combined_text → build vocab → vectorize → cosine → attach breakdown → sort desc
- [x] Verify: full pipeline returns 7 ranked results, HMSI #1 (29.14%), HMD #2 (20.15%), HMTI #3 (13.92%)

---

## Phase 3 — Streamlit UI (`app.py`)

### Task 3.1: Create page config and header ✅
- [x] Set `st.set_page_config(page_title="Sistem Rekomendasi Hima", layout="wide")`
- [x] Display university logo 🎓, course name, and system title
- [x] Use `st.markdown()` for styled header (match wireframe from PRD §8)

### Task 3.2: Create input form with validation ✅
- [x] Render `st.text_area()` with placeholder text and character counter
- [x] Show real-time character count with color hint: `(n/500)`
- [x] On "CARI HIMA" button click, run `is_valid_input()`
- [x] Show `st.error()` for: too short, numbers-only, symbols-only
- [x] Store valid query in `st.session_state['query']`

### Task 3.3: Create results display — ranked cards ✅
- [x] After valid submission, call `compute_ranking()` with `st.spinner`
- [x] Display "HASIL REKOMENDASI UNTUK ANDA" heading
- [x] For each ranked Hima, render a card with: rank number, name, description, percentage, progress bar
- [x] Color-coded legend: green ≥60%, orange ≥30%, red <30%
- [x] Cards ordered by cosine similarity descending

### Task 3.4: Create detail expander — formula breakdown ✅
- [x] Inside each card, add `st.expander("📐 Lihat Analisis Rumus")`
- [x] Display intersecting vocabulary tokens
- [x] Display vector Q and D side by side in code blocks
- [x] Show dot product: term-by-term using LaTeX → (q₁×d₁) + (q₂×d₂) + ...
- [x] Show norm Q and norm D values via LaTeX
- [x] Show full formula substitution with `st.latex()`
- [x] Final score displayed prominently

### Task 3.5: Add navigation and state reset ✅
- [x] Add "← KEMBALI" button with `on_click=_reset_to_input`
- [x] Clear session state (query, results) on back navigation
- [x] Handle edge case: all similarities = 0.0 → show `st.info()` message
- [x] Handle missing data files with `st.error()` + `st.stop()`

---

## Phase 4 — Testing

### Task 4.1: Write orthogonal test (T-01) ✅
- [x] Create test: query with "xylophone quantum entanglement" etc. — zero overlap
- [x] Assert all cosine similarity values == 0.0
- [x] File: `tests/test_vsm.py` → `TestOrthogonalQuery`

### Task 4.2: Write identical match test (T-02) ✅
- [x] Create test: query = exact Hima combined text (full_profile only)
- [x] Assert that Hima's cosine similarity == 1.0 (within 6 decimal places)
- [x] Assert ranked #1 is that Hima

### Task 4.3: Write stemming robustness test (T-03) ✅
- [x] Create test: "memasak berlari pelajaran" (affixed) vs "masak lari ajar" (root)
- [x] Assert all stem to same roots via Sastrawi
- [x] Assert high similarity >0.80 with Hima doc containing root words

### Task 4.4: Write input validation tests (T-04, T-05, T-06) ✅
- [x] Test empty string → rejected
- [x] Test whitespace-only → rejected
- [x] Test numbers-only → rejected  
- [x] Test symbols-only → rejected
- [x] Test <50 chars → rejected
- [x] Test exactly 50 chars → accepted
- [x] Test valid Indonesian sentence → accepted

### Task 4.5: Write zero-norm guard test (T-07) ✅
- [x] Query with zero-vector → cosine = 0.0 (no crash)
- [x] Both vectors zero → cosine = 0.0
- [x] Real stopwords-only query → empty tokens → zero vector → 0.0

### Task 4.6: Run all tests and verify ✅
- [x] Run `python -m unittest discover tests/ -v`
- [x] All **65 tests pass** with OK status (0 failures)

---

## Phase 5 — Polish & Documentation

### Task 5.1: Write README.md ✅
- [x] Project title and description
- [x] Setup instructions: clone, `pip install -r requirements.txt`, `streamlit run app.py`
- [x] Tech stack overview with version numbers
- [x] Mathematical explanation (VSM, Cosine Similarity formula, pipeline diagram)
- [x] Testing instructions with command examples
- [x] Project structure tree
- [x] Academic context note (manual loops for grading)

### Task 5.2: Error handling pass ✅
- [x] Lazy Sastrawi stemmer init with `_get_stemmer()` — warns and skips if unavailable
- [x] `load_stopwords_safe()` — returns empty set instead of crashing on missing file
- [x] `load_hima_data()` — raises clear FileNotFoundError / ValueError for bad data
- [x] Streamlit `main()` catches FileNotFoundError, ValueError, and generic Exception with user-friendly messages
- [x] `stem_tokens()` falls back to returning tokens as-is if stemmer is unavailable

### Task 5.3: Demo dry-run ✅
- [x] Full pipeline verified: load → preprocess → vectorize → cosine → rank
- [x] Sample query returns 7 ranked results
- [x] Top: HMSI 29.14%, HMD 20.15%, HMTI 13.92%
- [x] All breakdown keys present (vocab, vec_q, vec_d, dot_product, norm_q, norm_d, cosine)
- [x] Missing-file error handling tested (stopwords → empty set, hima.json → clear error)
- [x] All 65 unit tests pass

---

## Summary

| Phase | # Tasks | Status |
|---|---|---|
| Phase 1 — Foundation | 3 | ✅ Complete |
| Phase 2 — Core Engine | 11 | ✅ Complete |
| Phase 3 — Streamlit UI | 5 | ✅ Complete |
| Phase 4 — Testing | 6 | ✅ Complete |
| Phase 5 — Polish | 3 | ✅ Complete |
| **Total** | **28** | **✅ All Done** |

---

> **Tip:** Work sequentially within each phase. Phase 2 is the critical path — every function there is a dependency for Phase 3.
