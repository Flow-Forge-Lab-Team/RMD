import unittest

from rmd import Candidate, Embedding, SQLiteIndex, match, rank


class ThresholdTests(unittest.TestCase):
    def test_cutoff_preserves_keywords_references_and_rare_terms(self):
        rows = [
            Candidate("weak", "chair", similarity=0.001),
            Candidate("exact", "bike", similarity=0.49),
            Candidate("code", "LX-20", similarity=0.1),
            Candidate("boundary", "cycle", similarity=0.5),
        ]
        self.assertEqual(rank("bike LX-20", rows), ["code", "boundary", "exact", "weak"])
        self.assertEqual(
            rank("bike LX-20", rows, min_similarity=0.5), ["code", "boundary", "exact"]
        )
        full = [Candidate(i, str(i), similarity=1) for i in range(5)]
        self.assertEqual(rank("bike", full + rows, min_similarity=1), [0, 1, 2, 3, "exact"])

    def test_cutoff_precedes_recency_banding(self):
        rows = [Candidate(1, "old", 1, 0.901), Candidate(2, "new", 2, 0.899)]
        self.assertEqual(rank("other", rows), [2, 1])
        self.assertEqual(rank("other", rows, min_similarity=0.9), [1])
        self.assertEqual(rank("other", [Candidate(1, "one", similarity=5)], min_similarity=5), [1])

    def test_cosine_filter_and_keyword_fallback(self):
        query = Embedding("v1", (1, 0))
        rows = [
            (Candidate("a", "chair"), Embedding("v1", (3, 4))),
            (Candidate("b", "bike"), None),
        ]
        self.assertEqual(match("bike", query, rows, min_similarity=0.6), ["a", "b"])
        self.assertEqual(match("bike", None, rows, min_similarity=1), ["b"])
        with SQLiteIndex(":memory:") as index:
            for item, vector in rows:
                index.put("test", item.source_id, item.text, embedding=vector)
            hits = index.search("test", "bike", query_embedding=query, min_similarity=0.61)
            self.assertEqual([hit.source_id for hit in hits], ["b"])

    def test_unit_cutoff_includes_identical_directions(self):
        vector = Embedding("v1", (1, 1))
        scaled = Embedding("v1", (2, 2))
        rows = [(Candidate("a", "chair"), vector), (Candidate("b", "desk"), scaled)]
        self.assertEqual(match("other", vector, rows, min_similarity=1), ["a", "b"])
        with SQLiteIndex(":memory:") as index:
            index.put("test", "a", "chair", embedding=vector)
            hits = index.search("test", "other", query_embedding=vector, min_similarity=1)
            self.assertEqual([hit.source_id for hit in hits], ["a"])

    def test_invalid_even_when_no_candidates(self):
        for value in (float("nan"), float("inf"), -0.1, True, None, "0.1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rank("q", [], min_similarity=value)
            with self.assertRaises(ValueError):
                match("q", None, [], min_similarity=value)
        with SQLiteIndex(":memory:") as index, self.assertRaises(ValueError):
            index.search("test", "q", min_similarity=1.01, eligible_ids=[])
