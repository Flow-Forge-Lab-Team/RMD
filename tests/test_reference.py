import unittest

from rmd import Candidate, Embedding, SQLiteIndex, match, rank


class ReferenceTests(unittest.TestCase):
    def test_only_the_whole_literal_can_match(self):
        near = ["BN-24", "XBN-42", "BN-420", "BN-42/A", "BN-42.3", "A/BN-42",
                "BN-42_1", "bn-42", "BN-042", "BN-42-B"]
        rows = [Candidate(code, code, similarity=1, name_match=True) for code in near]
        rows.append(Candidate("exact", "See (BN-42)."))
        self.assertEqual(rank("BN-42", iter(rows), required_reference="BN-42"), ["exact"])
        self.assertEqual(rank("BN-99", rows, required_reference="BN-99"), [])
        self.assertEqual(rank("BN-42/A", rows, required_reference="BN-42/A"), ["BN-42/A"])
        self.assertTrue(rank("BN-99", rows))

    def test_hybrid_and_keyword_only_keep_scope(self):
        v = Embedding("demo", (1, 0))
        candidates = [(Candidate("other", "BN-24 lamp"), v), (Candidate("exact", "BN-42 switch"), None)]
        with SQLiteIndex(":memory:") as index:
            for item, vector in candidates:
                index.put("tools", item.source_id, item.text, embedding=vector)
            index.put("tools", "private", "BN-42 lamp", embedding=v)
            for vector in (None, v):
                self.assertEqual(match("BN-42 lamp", vector, candidates, required_reference="BN-42"), ["exact"])
                hits = index.search("tools", "BN-42 lamp", query_embedding=vector,
                                    eligible_ids=["other", "exact"], required_reference="BN-42")
                self.assertEqual([h.source_id for h in hits], ["exact"])

    def test_explicit_rarity_corpus_uses_the_same_reference_filter(self):
        rows = [Candidate(i, f"BN-42 lamp {i}", similarity=1) for i in range(5)]
        rows.append(Candidate(5, "BN-42 nozzle"))
        rows.extend(Candidate(i, f"BN-24 nozzle {i}") for i in range(6, 12))
        implicit = rank("nozzle", rows, required_reference="BN-42")
        explicit = rank("nozzle", rows, distinct_texts=(row.text for row in rows), required_reference="BN-42")
        self.assertEqual(implicit, [0, 1, 2, 3, 5])
        self.assertEqual(explicit, implicit)

    def test_invalid_reference_even_without_candidates(self):
        with SQLiteIndex(":memory:") as index:
            for ref in ("", "BN 42", "BN-", ".42", " BN-42", True, 42):
                with self.subTest(ref=ref):
                    with self.assertRaises(ValueError):
                        rank("q", [], required_reference=ref)
                    with self.assertRaises(ValueError):
                        match("q", None, [], required_reference=ref)
                    with self.assertRaises(ValueError):
                        index.search("tools", "q", eligible_ids=[], required_reference=ref)
