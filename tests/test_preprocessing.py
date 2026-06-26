"""
Unit tests for the NLP preprocessing module.

Covers:  case_folding, tokenization, input validation (T‑04/05/06),
         stopword removal, stemming, and the full preprocess pipeline.
"""

import sys
import unittest
from pathlib import Path

# Ensure the project root is on sys.path so `engine` imports resolve
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from engine.preprocessing import (
    case_fold,
    is_valid_input,
    preprocess,
    remove_stopwords,
    stem_tokens,
    tokenize,
)
from engine.config import MIN_QUERY_LENGTH, load_stopwords


# ============================================================================
# Helpers for tests
# ============================================================================

def _make_long_enough(base: str) -> str:
    """Pad a short string to meet the MIN_QUERY_LENGTH requirement."""
    if len(base) >= MIN_QUERY_LENGTH:
        return base
    # Repeat the base until it's long enough (minimum 50 chars)
    repeats = (MIN_QUERY_LENGTH // len(base)) + 2
    return (base + " ") * repeats


# ============================================================================
# Test Cases
# ============================================================================

class TestCaseFolding(unittest.TestCase):
    """case_fold should lower-case the input."""

    def test_mixed_case(self):
        self.assertEqual(case_fold("Saya Suka Pemrograman"), "saya suka pemrograman")

    def test_already_lower(self):
        self.assertEqual(case_fold("sudah kecil semua"), "sudah kecil semua")

    def test_all_caps(self):
        self.assertEqual(case_fold("HIMA SISTEM INFORMASI"), "hima sistem informasi")


class TestTokenization(unittest.TestCase):
    """tokenize should split on whitespace and strip edge punctuation."""

    def test_simple_split(self):
        self.assertEqual(
            tokenize("saya suka pemrograman web"),
            ["saya", "suka", "pemrograman", "web"],
        )

    def test_trailing_punctuation(self):
        self.assertEqual(
            tokenize("saya, suka pemrograman web!"),
            ["saya", "suka", "pemrograman", "web"],
        )

    def test_multiple_spaces(self):
        self.assertEqual(
            tokenize("saya   suka    pemrograman"),
            ["saya", "suka", "pemrograman"],
        )

    def test_numbers_preserved(self):
        self.assertEqual(
            tokenize("versi 3 0 dari aplikasi"),
            ["versi", "3", "0", "dari", "aplikasi"],
        )

    def test_empty_result_on_punctuation_only(self):
        """Tokens that become empty after stripping are discarded."""
        self.assertEqual(tokenize("! @ # $"), [])


class TestInputValidation(unittest.TestCase):
    """Input validation per PRD FR‑1 (T‑04, T‑05, T‑06)."""

    # ---- T-04: empty / whitespace-only query ----
    def test_empty_string_rejected(self):
        valid, msg = is_valid_input("")
        self.assertFalse(valid)
        self.assertIn("50", msg)

    def test_whitespace_only_rejected(self):
        valid, msg = is_valid_input("   " * 20)  # 60 spaces
        self.assertFalse(valid)

    # ---- T-05: numbers-only query ----
    def test_numbers_only_rejected(self):
        valid, msg = is_valid_input("12345 67890 11111 22222 33333 44444 55555 66666")
        self.assertFalse(valid)

    def test_numbers_and_spaces_rejected(self):
        valid, _ = is_valid_input("1 2 3 4 5 " * 15)
        self.assertFalse(valid)

    # ---- T-06: too-short query (< 50 chars) ----
    def test_too_short_rejected(self):
        valid, msg = is_valid_input("saya suka")
        self.assertFalse(valid)
        self.assertIn("50", msg)

    def test_exactly_min_length_accepted(self):
        # Build a string exactly MIN_QUERY_LENGTH chars
        base = "saya suka belajar "
        text = (base * ((MIN_QUERY_LENGTH // len(base)) + 1))[:MIN_QUERY_LENGTH]
        valid, msg = is_valid_input(text)
        self.assertTrue(valid)

    # ---- symbols-only ----
    def test_symbols_only_rejected(self):
        valid, msg = is_valid_input("! @ # $ % ^ & * ( ) - + =" * 5)
        self.assertFalse(valid)

    # ---- valid input ----
    def test_valid_indonesian_sentence_accepted(self):
        text = "Saya sangat suka mempelajari pemrograman web dan desain antarmuka pengguna"
        valid, msg = is_valid_input(text)
        self.assertTrue(valid)
        self.assertEqual(msg, "")


class TestStopwordRemoval(unittest.TestCase):
    """remove_stopwords should filter tokens against the stopword set."""

    def setUp(self):
        self.stopwords = {"saya", "dan", "di", "ke", "yang", "dengan", "untuk"}

    def test_removes_known_stopwords(self):
        result = remove_stopwords(["saya", "suka", "coding"], self.stopwords)
        self.assertEqual(result, ["suka", "coding"])

    def test_case_insensitive_match(self):
        result = remove_stopwords(["SAYA", "Suka", "CODING"], self.stopwords)
        self.assertEqual(result, ["Suka", "CODING"])

    def test_no_stopwords_present(self):
        result = remove_stopwords(["python", "javascript", "golang"], self.stopwords)
        self.assertEqual(result, ["python", "javascript", "golang"])

    def test_all_stopwords(self):
        result = remove_stopwords(["saya", "dan", "di", "ke"], self.stopwords)
        self.assertEqual(result, [])


class TestStemming(unittest.TestCase):
    """stem_tokens should apply Sastrawi to reduce words to root forms."""

    def test_common_prefixes(self):
        # Sastrawi handles these common Indonesian prefixes / suffixes
        tokens = ["memasak", "berlari", "pelajaran"]
        result = stem_tokens(tokens)
        # Known Sastrawi behaviour:
        #   memasak → masak
        #   berlari → lari
        #   pelajaran → ajar
        self.assertEqual(result, ["masak", "lari", "ajar"])

    def test_already_root_words_unchanged(self):
        tokens = ["suka", "coding", "desain"]
        result = stem_tokens(tokens)
        self.assertEqual(result, ["suka", "coding", "desain"])

    def test_empty_list(self):
        self.assertEqual(stem_tokens([]), [])

    def test_single_token(self):
        result = stem_tokens(["mengembangkan"])
        self.assertEqual(result, ["kembang"])


class TestFullPreprocessPipeline(unittest.TestCase):
    """preprocess should chain all steps correctly."""

    def setUp(self):
        self.stopwords = load_stopwords()

    def test_returns_list_of_strings(self):
        result = preprocess("Saya suka pemrograman web", self.stopwords)
        self.assertIsInstance(result, list)
        for token in result:
            self.assertIsInstance(token, str)

    def test_stopwords_and_case_handled(self):
        # "Saya" and "sangat" are stopwords
        result = preprocess("Saya sangat suka pemrograman web", self.stopwords)
        self.assertNotIn("saya", result)
        self.assertNotIn("sangat", result)
        self.assertIn("suka", result)

    def test_stemming_applied(self):
        # "mempelajari" → "ajar"
        result = preprocess("Saya mempelajari pemrograman web dan basis data", self.stopwords)
        # "mempelajari" should stem to "ajar"
        self.assertIn("ajar", result)

    def test_empty_text(self):
        result = preprocess("", self.stopwords)
        self.assertEqual(result, [])

    def test_only_stopwords(self):
        # After removing stopwords, no tokens remain
        result = preprocess("saya dan dengan untuk di ke yang", self.stopwords)
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
