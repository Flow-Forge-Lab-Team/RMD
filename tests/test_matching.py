import unittest

from rmd import Candidate, Embedding, match, tokens


def vector(*values):
    return Embedding("sample", values)


class MatchingTests(unittest.TestCase):
    def test_paraphrase_without_shared_terms_and_cosine_order(self):
        query = "repair bicycle"
        passage = "fix bike"
        self.assertFalse(tokens(query) & tokens(passage))
        rows = [
            (Candidate("partial", "service vehicle"), vector(100, 100)),
            (Candidate("best", passage), vector(0.1, 0)),
            (Candidate("opposite", "discard"), vector(-1, 0)),
            (Candidate("orthogonal", "other"), vector(0, 1)),
        ]
        self.assertEqual(match(query, vector(2, 0), iter(rows)), ["best", "partial"])

    def test_rounding_cannot_promote_an_orthogonal_vector(self):
        rows = [(Candidate(1, "unrelated"), vector(1, 4, -5)), (Candidate(2, "lamp"), None)]
        self.assertEqual(match("lamp", vector(1, 1, 1), rows), [2])

    def test_missing_vectors_use_only_keywords(self):
        stale = Candidate(1, "unrelated", similarity=1)
        rows = [
            (stale, None),
            (Candidate(2, "lamp"), None),
            (Candidate(3, "lamp parts", keyword_score=2), None),
        ]
        self.assertEqual(match("lamp", vector(1), rows), [3, 2])
        self.assertEqual(match("lamp", None, [(stale, vector(1)), *rows[1:]]), [3, 2])
        self.assertEqual(stale.similarity, 1)

    def test_preserves_metadata_ties_and_source_identity(self):
        key = object()
        rows = [
            (Candidate(key, "one", timestamp=1), vector(1)),
            (Candidate(2, "two", timestamp=2), vector(1)),
            (Candidate(3, "three", timestamp=2), vector(1)),
            (Candidate(4, "north studio", name_match=True), None),
        ]
        self.assertEqual(match("north", vector(1), rows), [4, 2, 3, key])
        self.assertEqual(match("north", vector(1), rows, recency=False), [4, key, 2, 3])

    def test_finite_extremes_and_input_snapshot(self):
        values = [1.7e308, 1.7e308]
        query = Embedding("sample", values)
        values.clear()
        rows = [(Candidate(1, "tiny"), vector(5e-324, 5e-324))]
        self.assertEqual(match("other", query, rows), [1])
        self.assertEqual(match("other", vector(1, 0), rows, min_similarity=0.7), [1])
        self.assertEqual(match("other", vector(1, 0), rows, min_similarity=0.8), [])
        scaled = [
            (Candidate("base", "base"), vector(1, 9)),
            (Candidate("triple", "triple"), vector(3, 27)),
        ]
        self.assertEqual(match("other", vector(1, 9), scaled, min_similarity=1), ["base", "triple"])

    def test_invalid_embeddings(self):
        invalid = [(), (True,), (0, 0), ("private",), (10**500,)]
        invalid.extend((float(value),) for value in ("nan", "inf", "-inf"))
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError) as error:
                vector(*values)
            self.assertNotIn("private", str(error.exception))
        with self.assertRaises(ValueError):
            Embedding(" ", (1,))

    def test_incompatible_embeddings_do_not_expose_inputs(self):
        for embedding in [Embedding("private", (42,)), vector(42, 1)]:
            with self.assertRaises(ValueError) as error:
                match("private", vector(1), [(Candidate("private", "private"), embedding)])
            self.assertNotIn("private", str(error.exception))
            self.assertNotIn("42", str(error.exception))
