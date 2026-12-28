import unittest

from rmd import Candidate, Embedding, SQLiteIndex, match, rank


class CoverageTests(unittest.TestCase):
    def test_fraction_counts_distinct_whole_terms(self):
        rows = [Candidate("hours", "Férry departure"), Candidate("fare", "Ferry ticket")]
        query = "ferry ferry ticket price"
        self.assertEqual(rank(query, rows), ["fare", "hours"])
        self.assertEqual(rank(query, rows, min_lexical_coverage=1 / 3), ["fare", "hours"])
        self.assertEqual(rank(query, rows, min_lexical_coverage=2 / 3), ["fare"])
        self.assertEqual(rank(query, rows, min_lexical_coverage=0.7), [])
        self.assertEqual(rank("BN-42", [Candidate(1, "BN-99")], min_lexical_coverage=0.1), [])
        self.assertEqual(rank("BN-42", [Candidate(1, "BN-42/A")], min_lexical_coverage=1), [])

    def test_name_and_rare_term_cannot_restore_partial_hits(self):
        rows = [Candidate(i, f"item {i}", similarity=1) for i in range(5)]
        rows.extend([Candidate("name", "lamp", name_match=True), Candidate("rare", "123")])
        self.assertEqual(rank("lamp 123", rows, min_lexical_coverage=1), list(range(5)))
        self.assertEqual(rank("", rows, min_lexical_coverage=1), list(range(5)))

    def test_required_query_reference_qualifies_at_full_coverage(self):
        rows = [Candidate("a", "BN-42"), Candidate("b", "BN-24", similarity=1)]
        self.assertEqual(rank("BN-42 marker", rows, required_reference="BN-42", min_lexical_coverage=1), ["a"])
        self.assertEqual(rank("42 marker", rows, required_reference="BN-42", min_lexical_coverage=1), [])

    def test_semantic_channel_is_independent_and_fallback_respects_coverage(self):
        v = Embedding("v1", (1, 0))
        rows = [(Candidate("times", "ferry times"), None), (Candidate("fare", "crossing cost"), v)]
        query = "ferry ticket price"
        with SQLiteIndex(":memory:") as index:
            for item, vector in rows:
                index.put("port", item.source_id, item.text, embedding=vector)
            for vector, expected in ((None, []), (v, ["fare"])):
                self.assertEqual(match(query, vector, rows, min_lexical_coverage=0.5), expected)
                hits = index.search("port", query, query_embedding=vector, min_lexical_coverage=0.5)
                self.assertEqual([hit.source_id for hit in hits], expected)

    def test_invalid_even_with_empty_scope(self):
        with SQLiteIndex(":memory:") as index:
            for value in (float("nan"), float("inf"), -0.1, 1.01, True, None, "0.1"):
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):
                        rank("q", [], min_lexical_coverage=value)
                    with self.assertRaises(ValueError):
                        match("q", None, [], min_lexical_coverage=value)
                    with self.assertRaises(ValueError):
                        index.search("test", "q", eligible_ids=[], min_lexical_coverage=value)
