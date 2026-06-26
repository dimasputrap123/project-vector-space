"""
Vector Space Model (VSM) Engine — Core Mathematics Module

Implements the linear-algebra pipeline required by PRD §3:

    1. Vocabulary building (unique tokens across corpus)
    2. Term‑Frequency vectorization (manual loop — academic requirement)
    3. Dot Product (explicit for‑loop — no numpy.dot)
    4. Vector Norm / Magnitude (explicit for‑loop + math.sqrt)
    5. Cosine Similarity → float 0.0 … 1.0
    6. Ranking orchestrator (ties all steps together)

All vector operations use **manual array iteration** in compliance with
PRD FR‑3 so the academic grading can inspect the explicit computation.
"""

import math

from engine.preprocessing import preprocess


# ---- 1. Vocabulary Builder --------------------------------------------------
def build_vocabulary(all_docs: list[list[str]]) -> list[str]:
    """
    Collect every unique token across all document token-lists and return
    them in a consistent (sorted) order so vector indices stay stable.

    Args:
        all_docs: A list where each element is a list of preprocessed tokens
                  for one document (including the query).

    Returns:
        Alphabetically sorted list of unique vocabulary terms.

    >>> build_vocabulary([['a', 'b'], ['b', 'c']])
    ['a', 'b', 'c']
    """
    vocab_set: set[str] = set()
    for doc_tokens in all_docs:
        for token in doc_tokens:
            vocab_set.add(token)

    # Sort so that every vector built from this vocabulary has a
    # deterministic index→token mapping.
    return sorted(vocab_set)


# ---- 2. Term‑Frequency Vectorization ----------------------------------------
def term_frequency_vector(tokens: list[str], vocabulary: list[str]) -> list[int]:
    """
    Build a TF vector for a single document against the global vocabulary.

    Uses an **explicit manual loop** — no collections.Counter — so the
    counting logic stays visible for academic assessment (PRD FR‑3).

    Args:
        tokens: Preprocessed tokens for one document.
        vocabulary: Ordered vocabulary list (from build_vocabulary).

    Returns:
        Integer vector of the same length as vocabulary, where each
        position holds the count of that vocabulary word in `tokens`.

    >>> term_frequency_vector(['a', 'a', 'b'], ['a', 'b', 'c'])
    [2, 1, 0]
    """
    vec = []
    for _ in range(len(vocabulary)):
        vec.append(0)

    for token in tokens:
        # Find the index of this token in the vocabulary
        for i in range(len(vocabulary)):
            if vocabulary[i] == token:
                vec[i] += 1
                break

    return vec


# ---- 3. Dot Product (explicit manual loop) ----------------------------------
def dot_product(vec_a: list, vec_b: list) -> float:
    """
    Compute the dot (inner) product of two vectors using an **explicit
    for‑loop** over indices — no numpy.dot, no sum() comprehension.

    PRD FR‑3 requires the operation to be written out manually so the
    academic reviewer can trace each multiplication step.

    Args:
        vec_a, vec_b: Numeric vectors of equal length.

    Returns:
        Σ (a_i × b_i) as a float.

    >>> dot_product([1, 2, 3], [4, 5, 6])
    32.0
    """
    total = 0.0
    n = len(vec_a)
    for i in range(n):
        total += vec_a[i] * vec_b[i]
    return total


# ---- 4. Vector Norm / Magnitude (explicit manual loop) ----------------------
def vector_norm(vec: list) -> float:
    """
    Compute the Euclidean norm (magnitude) of a vector.

    Implements ‖v‖ = √ Σ(v_i²) using a **manual for‑loop** — no
    numpy.linalg.norm allowed (PRD FR‑3).

    Args:
        vec: Numeric vector.

    Returns:
        Euclidean length of the vector.

    >>> vector_norm([3, 4])
    5.0
    """
    sum_squares = 0.0
    for i in range(len(vec)):
        sum_squares += vec[i] * vec[i]
    return math.sqrt(sum_squares)


# ---- 5. Cosine Similarity ---------------------------------------------------
def cosine_similarity(vec_q: list[int], vec_d: list[int]) -> float:
    """
    Compute the cosine similarity between a query vector and a document
    vector.

        sim(Q, D) = (Q · D) / (‖Q‖ × ‖D‖)

    Handles the zero‑norm edge case: if either vector has magnitude 0
    (e.g. query consists entirely of stopwords), the function returns 0.0
    instead of raising a division‑by‑zero error.

    Args:
        vec_q: Query TF vector.
        vec_d: Document TF vector.

    Returns:
        Cosine similarity as a float in [0.0, 1.0].

    >>> cosine_similarity([1, 0, 1], [1, 1, 1])
    0.8164965809277261
    """
    dot = dot_product(vec_q, vec_d)
    norm_q = vector_norm(vec_q)
    norm_d = vector_norm(vec_d)

    # Guard against zero‑norm vectors (e.g. empty query after preprocessing)
    if norm_q == 0.0 or norm_d == 0.0:
        return 0.0

    return dot / (norm_q * norm_d)


# ---- 6. Ranking Orchestrator ------------------------------------------------
def compute_ranking(
    query_text: str,
    hima_docs: list[dict],
    stopwords: set[str],
) -> list[dict]:
    """
    Execute the complete VSM pipeline for a user query against all Hima
    profiles and return results ranked by cosine similarity (descending).

    Steps:
        1. Preprocess the query.
        2. Preprocess each Hima doc (concatenating full_profile, visi_misi,
           and program_kerja into a single combined text).
        3. Build the global vocabulary from query + all docs.
        4. Vectorize query and every doc as TF vectors.
        5. Compute cosine similarity for each doc.
        6. Attach a full formula breakdown to each result.
        7. Sort descending by cosine score.

    Args:
        query_text:  Raw interest narrative from the student.
        hima_docs:   List of Hima dicts (as stored in data/hima.json).
        stopwords:   Set of Indonesian stopwords.

    Returns:
        A list of result dicts sorted highest→lowest cosine similarity.
        Each dict has keys:

        - **id**, **name**, **description**: From the Hima profile.
        - **score**: Cosine similarity float (0.0 … 1.0).
        - **breakdown**: Dict with keys ``vocab``, ``vec_q``, ``vec_d``,
          ``dot_product``, ``norm_q``, ``norm_d``, ``cosine``.
    """
    # --- Preprocess query ---
    query_tokens = preprocess(query_text, stopwords)

    # --- Preprocess each Hima document ---
    doc_texts: list[str] = []
    doc_tokens_list: list[list[str]] = []

    for hima in hima_docs:
        # Concatenate the descriptive fields into one combined text
        combined = " ".join([
            hima.get("full_profile", ""),
            hima.get("visi_misi", ""),
            hima.get("program_kerja", ""),
        ])
        doc_texts.append(combined)
        tokens = preprocess(combined, stopwords)
        doc_tokens_list.append(tokens)

    # --- Build vocabulary (query + all docs) ---
    all_token_lists = [query_tokens] + doc_tokens_list
    vocabulary = build_vocabulary(all_token_lists)

    # --- Vectorize query ---
    vec_q = term_frequency_vector(query_tokens, vocabulary)

    # --- Vectorize each doc, compute cosine, attach breakdown ---
    results: list[dict] = []

    for idx, doc_tokens in enumerate(doc_tokens_list):
        vec_d = term_frequency_vector(doc_tokens, vocabulary)

        dot = dot_product(vec_q, vec_d)
        norm_q = vector_norm(vec_q)
        norm_d = vector_norm(vec_d)

        # Compute cosine with zero-norm guard
        if norm_q == 0.0 or norm_d == 0.0:
            score = 0.0
        else:
            score = dot / (norm_q * norm_d)

        # Map vocabulary indices back to words for display
        vocab_words = []
        vec_q_display = []
        vec_d_display = []
        for i in range(len(vocabulary)):
            if vec_q[i] > 0 or vec_d[i] > 0:
                vocab_words.append(vocabulary[i])
                vec_q_display.append(vec_q[i])
                vec_d_display.append(vec_d[i])

        results.append({
            "id": hima_docs[idx]["id"],
            "name": hima_docs[idx]["name"],
            "description": hima_docs[idx]["description"],
            "score": score,
            "breakdown": {
                "vocab": vocab_words,
                "vec_q": vec_q_display,
                "vec_d": vec_d_display,
                "dot_product": dot,
                "norm_q": norm_q,
                "norm_d": norm_d,
                "cosine": score,
            },
        })

    # --- Sort descending by cosine score ---
    results.sort(key=lambda r: r["score"], reverse=True)

    return results
