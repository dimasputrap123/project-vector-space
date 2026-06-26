"""
Text Preprocessing Module — Indonesian NLP Pipeline

Implements the full preprocessing chain required by the VSM engine:
    1. Case folding (lowercasing)
    2. Tokenization (whitespace split + edge-punctuation stripping)
    3. Stopword removal
    4. Stemming via Sastrawi

Also includes input validation for the query textarea (FR-1).
"""

import re
import string
import warnings

from engine.config import MIN_QUERY_LENGTH

# ---- Sastrawi stemmer (lazy-initialized with error handling) ----------------
_stemmer = None


def _get_stemmer():
    """
    Lazily initialize the Sastrawi stemmer.

    Returns the stemmer instance, or None if Sastrawi is not available.
    Emits a RuntimeWarning on import failure so the user knows stemming
    will be skipped.
    """
    global _stemmer
    if _stemmer is not None:
        return _stemmer
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        _stemmer = StemmerFactory().create_stemmer()
    except ImportError:
        warnings.warn(
            "Sastrawi library tidak tersedia. Stemming akan dilewati. "
            "Install dengan: pip install Sastrawi",
            RuntimeWarning,
        )
        _stemmer = False  # sentinel — tried and failed
    except Exception as exc:
        warnings.warn(
            f"Gagal menginisialisasi Sastrawi stemmer: {exc}. "
            "Stemming akan dilewati.",
            RuntimeWarning,
        )
        _stemmer = False
    return _stemmer if _stemmer is not False else None


# ---- 1. Case Folding --------------------------------------------------------
def case_fold(text: str) -> str:
    """
    Convert text to lowercase.

    >>> case_fold("Saya Suka Pemrograman")
    'saya suka pemrograman'
    """
    return text.lower()


# ---- 2. Tokenization --------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """
    Split text by whitespace and strip punctuation from token edges.

    Tokens that become empty after stripping are discarded.

    >>> tokenize("Saya suka, pemrograman web!")
    ['saya', 'suka', 'pemrograman', 'web']
    """
    # List of punctuation characters (including Indonesian quotes)
    _PUNCT_TRANS = str.maketrans("", "", string.punctuation + "”“‘’–—…")

    tokens = []
    for raw in text.split():
        cleaned = raw.translate(_PUNCT_TRANS)
        # Keep only tokens that still have content after stripping
        if cleaned:
            tokens.append(cleaned)
    return tokens


# ---- 3. Input Validation ----------------------------------------------------
def is_valid_input(text: str) -> tuple[bool, str]:
    """
    Validate the user's query input against FR-1 criteria.

    Rules:
        - Must be at least MIN_QUERY_LENGTH characters.
        - Must NOT consist solely of digits / symbols.
        - Must contain at least some alphabetic characters.

    Args:
        text: Raw query string from the textarea.

    Returns:
        (is_valid, error_message).  When is_valid is True, error_message
        is an empty string.

    >>> is_valid_input("ab")  # too short
    (False, '...')
    >>> is_valid_input("12345 67890")  # numbers only
    (False, '...')
    """
    stripped = text.strip()

    # --- length check ---
    if len(stripped) < MIN_QUERY_LENGTH:
        return (
            False,
            f"Minimal {MIN_QUERY_LENGTH} karakter diperlukan. "
            f"Saat ini baru {len(stripped)} karakter.",
        )

    # --- check that there is at least some alphabetic content ---
    # Remove spaces, digits, punctuation — if nothing remains → reject
    alpha_only = re.sub(r"[^a-zA-Z]", "", stripped)
    if len(alpha_only) == 0:
        return (
            False,
            "Input harus mengandung kata/kalimat bermakna, "
            "bukan hanya angka atau simbol.",
        )

    return True, ""


# ---- 4. Stopword Removal ----------------------------------------------------
def remove_stopwords(tokens: list[str], stopwords: set[str]) -> list[str]:
    """
    Filter out tokens that appear in the stopword set.

    Comparison is case-insensitive (stopwords set is expected to be
    lowercased).

    >>> remove_stopwords(['saya', 'suka', 'coding'], {'saya', 'dan'})
    ['suka', 'coding']
    """
    result = []
    for token in tokens:
        if token.lower() not in stopwords:
            result.append(token)
    return result


# ---- 5. Stemming ------------------------------------------------------------
def stem_tokens(tokens: list[str]) -> list[str]:
    """
    Apply Sastrawi stemmer to each token to reduce it to its root form.

    >>> stem_tokens(['memasak', 'berlari', 'pelajaran'])
    ['masak', 'lari', 'ajar']
    """
    stemmer = _get_stemmer()
    if stemmer is None:
        # Sastrawi unavailable — return tokens as-is
        return list(tokens)

    stemmed = []
    for token in tokens:
        try:
            root = stemmer.stem(token)
            stemmed.append(root)
        except Exception:
            # If stemming fails for any reason, keep the original token
            stemmed.append(token)
    return stemmed


# ---- 6. Full Pipeline -------------------------------------------------------
def preprocess(text: str, stopwords: set[str]) -> list[str]:
    """
    Run the complete Indonesian NLP preprocessing pipeline.

    Chain: case_fold → tokenize → remove_stopwords → stem_tokens

    Args:
        text: Raw input string.
        stopwords: Set of stopwords to filter out.

    Returns:
        List of root-word tokens ready for vectorization.

    >>> preprocess("Saya sangat suka pemrograman web", {'saya', 'sangat'})
    ['suka', 'program', 'web']
    """
    lower = case_fold(text)
    tokens = tokenize(lower)
    filtered = remove_stopwords(tokens, stopwords)
    stemmed = stem_tokens(filtered)
    return stemmed
