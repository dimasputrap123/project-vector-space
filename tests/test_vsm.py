"""
Unit tests for the Vector Space Model engine.

Covers:  vocabulary builder, TF vectorization, dot product, vector norm,
         cosine similarity, orthogonal query (T‑01), identical query (T‑02),
         stemming robustness (T‑03), zero‑norm guard (T‑07), and the
         full ranking orchestrator.
"""

import json
import sys
import unittest
from pathlib import Path

# Ensure the project root is on sys.path so `engine` imports resolve
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from engine.vsm import (
    build_vocabulary,
    compute_ranking,
    cosine_similarity,
    dot_product,
    term_frequency_vector,
    vector_norm,
)
from engine.preprocessing import preprocess
from engine.config import load_stopwords, DEFAULT_HIMA_PATH


# ============================================================================
# Test Cases — Unit Math Functions
# ============================================================================

class TestVocabularyBuilder(unittest.TestCase):
    """build_vocabulary should collect unique tokens sorted alphabetically."""

    def test_simple_union(self):
        vocab = build_vocabulary([["a", "b"], ["b", "c"]])
        self.assertEqual(vocab, ["a", "b", "c"])

    def test_sorted_output(self):
        vocab = build_vocabulary([["z"], ["a"], ["m"]])
        self.assertEqual(vocab, ["a", "m", "z"])

    def test_single_doc(self):
        vocab = build_vocabulary([["desain", "data", "web"]])
        self.assertEqual(vocab, ["data", "desain", "web"])

    def test_empty_docs(self):
        vocab = build_vocabulary([])
        self.assertEqual(vocab, [])

    def test_duplicates_across_docs(self):
        vocab = build_vocabulary([["x", "x"], ["x", "y"]])
        self.assertEqual(vocab, ["x", "y"])


class TestTermFrequencyVectorizer(unittest.TestCase):
    """TF vector must use manual loops (no collections.Counter)."""

    def test_basic_counting(self):
        vec = term_frequency_vector(["a", "a", "b"], ["a", "b", "c"])
        self.assertEqual(vec, [2, 1, 0])

    def test_empty_tokens(self):
        vec = term_frequency_vector([], ["a", "b"])
        self.assertEqual(vec, [0, 0])

    def test_empty_vocabulary(self):
        vec = term_frequency_vector(["a", "b"], [])
        self.assertEqual(vec, [])

    def test_length_matches_vocabulary(self):
        tokens = ["web", "data", "web"]
        vocab = ["a", "b", "c", "data", "web"]
        vec = term_frequency_vector(tokens, vocab)
        self.assertEqual(len(vec), len(vocab))

    def test_all_non_matching(self):
        vec = term_frequency_vector(["x", "y"], ["a", "b", "c"])
        self.assertEqual(vec, [0, 0, 0])


class TestDotProduct(unittest.TestCase):
    """dot_product must use an explicit manual for‑loop (PRD FR‑3)."""

    def test_positive_numbers(self):
        self.assertEqual(dot_product([1, 2, 3], [4, 5, 6]), 32.0)

    def test_with_zeros(self):
        self.assertEqual(dot_product([1, 0, 1], [0, 5, 0]), 0.0)

    def test_single_element(self):
        self.assertEqual(dot_product([7], [3]), 21.0)

    def test_empty_vectors(self):
        self.assertEqual(dot_product([], []), 0.0)


class TestVectorNorm(unittest.TestCase):
    """vector_norm must use a manual loop + math.sqrt (PRD FR‑3)."""

    def test_pythagorean_triple(self):
        self.assertAlmostEqual(vector_norm([3, 4]), 5.0)

    def test_unit_vector(self):
        self.assertAlmostEqual(vector_norm([1, 0, 0]), 1.0)

    def test_zero_vector(self):
        self.assertEqual(vector_norm([0, 0, 0]), 0.0)

    def test_single_element(self):
        self.assertAlmostEqual(vector_norm([5]), 5.0)

    def test_empty_vector(self):
        self.assertEqual(vector_norm([]), 0.0)


class TestCosineSimilarity(unittest.TestCase):
    """Cosine similarity must compute dot/(norm_q * norm_d)."""

    def test_identical_vectors(self):
        cs = cosine_similarity([1, 2, 3], [1, 2, 3])
        self.assertAlmostEqual(cs, 1.0, places=6)

    def test_scaled_vectors(self):
        # [1,2,3] and [2,4,6] are collinear → cosine = 1.0
        cs = cosine_similarity([1, 2, 3], [2, 4, 6])
        self.assertAlmostEqual(cs, 1.0, places=6)

    def test_orthogonal_vectors(self):
        cs = cosine_similarity([1, 0, 0], [0, 1, 0])
        self.assertEqual(cs, 0.0)

    def test_partial_overlap(self):
        cs = cosine_similarity([1, 0, 1], [1, 1, 1])
        # Expected: dot=2, norms=√2 and √3, cos=2/√6≈0.8165
        self.assertAlmostEqual(cs, 0.8164965809277261, places=6)

    def test_empty_vectors(self):
        self.assertEqual(cosine_similarity([], []), 0.0)


# ============================================================================
# Test Cases — PRD Acceptance Tests
# ============================================================================

class TestZeroNormGuard(unittest.TestCase):
    """
    T‑07: Query that becomes empty after preprocessing (only stopwords)
    must not cause a division‑by‑zero error.
    """

    def setUp(self):
        self.stopwords = load_stopwords()

    def test_zero_norm_returns_zero(self):
        """cosine_similarity with a zero vector returns 0.0, not an error."""
        cs = cosine_similarity([0, 0, 0], [1, 2, 3])
        self.assertEqual(cs, 0.0)

    def test_both_zero_vectors(self):
        cs = cosine_similarity([0, 0], [0, 0])
        self.assertEqual(cs, 0.0)

    def test_real_stopwords_only_query(self):
        """End‑to‑end: a query of only stopwords → zero TF vector → cosine 0."""
        query = "dan yang di ke dari dengan untuk pada saya ini itu"
        hima_docs = [
            {
                "id": "test",
                "name": "Test Hima",
                "description": "Test",
                "full_profile": "pemrograman web desain data",
                "visi_misi": "menjadi unggul",
                "program_kerja": "workshop pelatihan",
            }
        ]
        results = compute_ranking(query, hima_docs, self.stopwords)
        # All scores should be 0.0 because query has zero norm
        for r in results:
            self.assertEqual(r["score"], 0.0)


class TestOrthogonalQuery(unittest.TestCase):
    """
    T‑01 (Pengujian Ortogonal / 90°):
    Query contains words that never appear in any Hima profile.
    Expected: all cosine similarity values == 0.0.
    """

    def setUp(self):
        self.stopwords = load_stopwords()
        self.hima_docs = [
            {
                "id": "hima_a",
                "name": "HIMA A",
                "description": "Organisasi A",
                "full_profile": "pemrograman web desain antarmuka pengguna",
                "visi_misi": "menjadi unggul dalam teknologi",
                "program_kerja": "workshop coding dan desain",
            },
            {
                "id": "hima_b",
                "name": "HIMA B",
                "description": "Organisasi B",
                "full_profile": "manajemen bisnis kewirausahaan pemasaran",
                "visi_misi": "mencetak wirausaha andal",
                "program_kerja": "seminar bisnis dan inkubasi startup",
            },
        ]

    def test_all_similarities_zero(self):
        """Query words have zero overlap with any Hima doc."""
        query = (
            "xylophone quantum entanglement biologi molekuler astronomi "
            "galaksi nebula kosmologi gravitasi relativitas partikel"
        )
        results = compute_ranking(query, self.hima_docs, self.stopwords)
        for r in results:
            self.assertEqual(
                r["score"], 0.0,
                f"Expected 0.0 for {r['name']}, got {r['score']:.6f}",
            )


class TestIdenticalQuery(unittest.TestCase):
    """
    T‑02 (Pengujian Kolinear / 0°):
    Query is exactly the combined text of one Hima.
    Expected: that Hima's similarity == 1.0 and it ranks #1.
    """

    def setUp(self):
        self.stopwords = load_stopwords()

    def test_exact_match_gives_cosine_one(self):
        """When query == Hima combined text, cosine must be 1.0."""
        hima_text = (
            "Himpunan Mahasiswa Sistem Informasi berfokus pada "
            "pengembangan kompetensi di bidang manajemen sistem informasi "
            "analisis basis data perancangan antarmuka pengguna dan "
            "integrasi teknologi informasi dalam proses bisnis organisasi "
            "unggul dalam pengembangan kompetensi sistem informasi "
            "menjadi jembatan antara mahasiswa dengan industri teknologi "
        )

        # Build the query from the full combined text so it matches exactly
        full_query = hima_text  # full_profile only
        hima_docs = [
            {
                "id": "hmsi",
                "name": "HIMA SISTEM INFORMASI (HMSI)",
                "description": "Fokus pada manajemen data",
                "full_profile": hima_text,
                "visi_misi": "",       # empty so combined text == full_profile
                "program_kerja": "",   # empty so combined text == full_profile
            },
            {
                "id": "other",
                "name": "HIMA LAIN",
                "description": "Organisasi lain",
                "full_profile": "topik yang benar benar berbeda sama sekali",
                "visi_misi": "",
                "program_kerja": "",
            },
        ]

        results = compute_ranking(full_query, hima_docs, self.stopwords)
        # The matching Hima should be #1 with score 1.0
        self.assertEqual(results[0]["id"], "hmsi")
        self.assertAlmostEqual(results[0]["score"], 1.0, places=6)

        # The non‑matching Hima should have a much lower score
        self.assertLess(results[1]["score"], 0.5)


class TestStemmingRobustness(unittest.TestCase):
    """
    T‑03 (Pengujian Robustness Stemming):
    Query uses affixed word forms while the Hima doc uses root forms.
    After Sastrawi stemming, both should map to the same vector index,
    producing high similarity.
    """

    def setUp(self):
        self.stopwords = load_stopwords()

    def test_affixed_query_matches_root_doc(self):
        """
        Query: "memasak berlari pelajaran" (affixed)
        Doc:   "masak lari ajar"                (root)
        After stemming both → ["masak", "lari", "ajar"] → identical vectors.
        """
        query = ("memasak berlari pelajaran " * 20)[:200]  # pad to 50+ chars
        hima_docs = [
            {
                "id": "test",
                "name": "Test Hima",
                "description": "Test",
                "full_profile": "masak lari ajar kegiatan masak lari ajar",
                "visi_misi": "masak lari ajar",
                "program_kerja": "masak lari ajar",
            },
        ]

        results = compute_ranking(query, hima_docs, self.stopwords)
        self.assertGreater(
            results[0]["score"], 0.80,
            f"Expected >0.80 after stemming, got {results[0]['score']:.4f}",
        )

    def test_preprocessing_stems_correctly(self):
        """Verify Sastrawi stems affixed forms to expected roots."""
        # Use preprocess directly to inspect tokens
        tokens = preprocess(
            "memasak berlari pelajaran mengembangkan",
            self.stopwords,
        )
        # All should be stemmed to root forms
        expected_roots = {"masak", "lari", "ajar", "kembang"}
        self.assertTrue(
            expected_roots.issubset(set(tokens)),
            f"Expected roots {expected_roots} in {tokens}",
        )


# ============================================================================
# Test Cases — Integration / Orchestrator
# ============================================================================

class TestRankingOrchestrator(unittest.TestCase):
    """Integration tests for compute_ranking with real data."""

    def setUp(self):
        self.stopwords = load_stopwords()
        with open(DEFAULT_HIMA_PATH, "r", encoding="utf-8") as f:
            self.hima_docs = json.load(f)

    def test_returns_all_hima(self):
        query = (
            "Saya suka dengan pemrograman web mendesain UI UX di Figma "
            "dan tertarik mempelajari manajemen basis data untuk sistem informasi"
        )
        results = compute_ranking(query, self.hima_docs, self.stopwords)
        self.assertEqual(len(results), len(self.hima_docs))

    def test_results_sorted_descending(self):
        query = (
            "Saya suka dengan pemrograman web mendesain UI UX di Figma "
            "dan tertarik mempelajari manajemen basis data"
        )
        results = compute_ranking(query, self.hima_docs, self.stopwords)
        scores = [r["score"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_scores_in_valid_range(self):
        query = (
            "saya suka pemrograman web desain antarmuka data basis "
            "sistem informasi teknologi komputer jaringan"
        )
        results = compute_ranking(query, self.hima_docs, self.stopwords)
        for r in results:
            self.assertGreaterEqual(r["score"], 0.0)
            self.assertLessEqual(r["score"], 1.0)

    def test_breakdown_keys_present(self):
        query = (
            "saya suka pemrograman web desain antarmuka data basis "
            "sistem informasi teknologi komputer jaringan"
        )
        results = compute_ranking(query, self.hima_docs, self.stopwords)
        for r in results:
            bd = r["breakdown"]
            for key in ["vocab", "vec_q", "vec_d", "dot_product", "norm_q", "norm_d", "cosine"]:
                self.assertIn(key, bd, f"Missing breakdown key: {key}")

    def test_hmsi_ranks_high_for_tech_query(self):
        """The tech‑oriented query should rank HMSI near the top."""
        query = (
            "saya suka pemrograman web desain antarmuka data basis "
            "sistem informasi teknologi komputer jaringan manajemen data "
            "analisis bisnis enterprise UI UX"
        )
        results = compute_ranking(query, self.hima_docs, self.stopwords)
        top_ids = [r["id"] for r in results[:3]]
        # HMSI (Sistem Informasi) should be in the top 3
        self.assertIn("hmsi", top_ids)


if __name__ == "__main__":
    unittest.main()
