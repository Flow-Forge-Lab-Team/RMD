import unittest

from rmd import Candidate, rank, tokens


def neighbors():
    return [Candidate(i, f"neighbor {i}", similarity=0.9) for i in range(5)]


class RankingTests(unittest.TestCase):
    def test_keyword_only_and_compound_tokens(self):
        self.assertEqual(tokens("Café_MX-13/A.2"), {"cafe", "mx", "13", "a", "2", "mx-13/a.2"})
        rows = [Candidate("a", "cafe"), Candidate("b", "Café invoice"), Candidate("c", "else")]
        self.assertEqual(rank("CAFE invoice", iter(rows)), ["b", "a"])
        self.assertEqual(rank("absent", rows), [])
        self.assertEqual(rank("absent", []), [])

    def test_explicit_name_then_reference_then_semantics(self):
        rows = neighbors() + [
            Candidate("a", "Studio ZX-24"),
            Candidate("b", "Northwind memo", name_match=True),
            Candidate("c", "unrelated", name_match=True),
        ]
        self.assertEqual(rank("Northwind ZX-24", rows), ["b", "a", 0, 1, 2])

    def test_exact_reference_and_component_match_are_distinct(self):
        rows = [Candidate(1, "QX 25", 20), Candidate(2, "QX-25", 10)]
        self.assertEqual(rank("QX-25", rows), [2, 1])

    def test_comparable_scores_prefer_newer_evidence_unless_disabled(self):
        rows = [Candidate(8, "one", 1, 0.903), Candidate(9, "two", 2, 0.901)]
        self.assertEqual(rank("other", rows), [9, 8])
        self.assertEqual(rank("other", rows, recency=False), [8, 9])

    def test_stable_ties_do_not_compare_identifiers(self):
        ids = ["b", 3, "a"]
        rows = [Candidate(key, f"page {key}", keyword_score=1) for key in ids]
        self.assertEqual(rank("page", rows), ids)

    def test_duplicates_keep_best_source_without_using_up_slots(self):
        rows = [Candidate(i, "duplicate", similarity=0.98) for i in range(100)]
        rows += [Candidate("best", "duplicate", similarity=0.99)] + neighbors()
        self.assertEqual(rank("other", rows), ["best", 0, 1, 2, 3])

    def test_repeated_source_across_search_channels(self):
        rows = [Candidate(1, "print order", similarity=0.7), Candidate(2, "print job")]
        rows.append(Candidate(1, "print order", keyword_score=1))
        self.assertEqual(rank("print", rows), [1, 2])

    def test_keyword_weight_breaks_a_tie(self):
        rows = [Candidate(1, "paper"), Candidate(2, "paper size", keyword_score=2)]
        self.assertEqual(rank("paper", rows), [2, 1])

    def test_distinct_text_frequency_is_lazy_and_scoped(self):
        reads = []

        def history():
            for i in range(6):
                reads.append(i)
                yield f"print {i}"

        rows = neighbors() + [Candidate(6, "print 2")] * 10
        self.assertEqual(rank("print", iter(rows)), [0, 1, 2, 3, 6])
        self.assertEqual(rank("neighbor", rows, distinct_texts=history()), list(range(5)))
        self.assertEqual(reads, [])
        self.assertEqual(rank("print", rows, distinct_texts=history()), list(range(5)))
        self.assertEqual(reads, list(range(6)))

    def test_missing_number_survives_full_semantic_pool(self):
        rows = neighbors() + [Candidate(i + 10, f"entry {i} item 842") for i in range(50)]
        self.assertEqual(rank("item 842", rows), [0, 1, 2, 3, 10])

    def test_non_finite_inputs_are_rejected(self):
        for field in ("timestamp", "keyword_score", "similarity"):
            for value in (float("inf"), float("-inf"), float("nan")):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    Candidate(1, "opaque", **{field: value})

    def test_rare_term_outside_lexical_shortlist(self):
        rows = neighbors() + [Candidate(i + 10, f"paper order {i}") for i in range(65)]
        rows.append(Candidate(88, "vellum"))
        self.assertEqual(rank("paper order vellum", rows), [0, 1, 2, 3, 88])

    def test_rescue_preserves_another_number(self):
        rows = neighbors()[:-1] + [Candidate(4, "invoice 71", similarity=0.8), Candidate(7, "invoice 86")]
        self.assertEqual(rank("71 86", rows), [0, 1, 2, 4, 7])

    def test_rescue_preserves_a_rare_word(self):
        rows = neighbors()[:-1] + [Candidate(4, "oak", similarity=0.8), Candidate(7, "fir")]
        self.assertEqual(rank("oak fir", rows), [0, 1, 2, 4, 7])

    def test_unique_reference_is_preserved_but_redundant_hit_can_yield(self):
        rows = [Candidate(i, f"RF-{i}") for i in range(5)] + [Candidate(42, "oak")]
        query = "RF-0 RF-1 RF-2 RF-3 RF-4 oak"
        self.assertEqual(rank(query, rows), list(range(5)))
        rows[4] = Candidate(4, "RF-3 copy")
        self.assertEqual(rank(query, rows), [0, 1, 2, 3, 42])

    def test_compound_query_code_rejects_partial_prefix_or_number_only(self):
        rows = [Candidate("buoy", "BN-42 marker buoy"), Candidate("bell", "BN-24 bell")]
        self.assertEqual(rank("BN-99", rows), [])
        self.assertEqual(rank("lookup AP-42", rows), [])
        self.assertEqual(rank("42", rows), ["buoy"])
        self.assertEqual(rank("BN-42/A", [Candidate("a", "BN-42/A"), Candidate("b", "BN-42 A")]), ["a", "b"])

    def test_slash_and_dot_codes_get_code_priority(self):
        rows = neighbors() + [Candidate("slash", "Batch LOT/42"), Candidate("dot", "Spec REV.12")]
        self.assertEqual(rank("LOT/42 REV.12", rows)[:2], ["slash", "dot"])

    def test_exact_code_survives_split_component_rescue(self):
        rows = [Candidate(i, f"RF-{i}") for i in range(5)] + [Candidate(9, "oak RF 4")]
        self.assertEqual(rank("RF-0 RF-1 RF-2 RF-3 RF-4 oak", rows), [0, 1, 2, 3, 4])

    def test_pure_letter_hyphenated_query_matches_components(self):
        rows = [
            Candidate("both", "local-first store"),
            Candidate("part", "local cache"),
            Candidate("other", "remote queue"),
        ]
        self.assertEqual(rank("local-first", rows), ["both", "part"])
        self.assertEqual(rank("local-first", rows, min_lexical_coverage=1), ["both"])

    def test_lexical_overlap_breaks_ties_within_semantic_band(self):
        rows = [
            Candidate("exact", "Inspect north locker valve", timestamp=1, similarity=0.654),
            Candidate("partial", "Inspect south locker valve", timestamp=2, similarity=0.654),
        ]
        self.assertEqual(rank("locker valve north", rows), ["exact", "partial"])

    def test_subthreshold_similarity_ranks_lexical_matches(self):
        rows = [
            Candidate("relevant", "Clean brass kettle lid", timestamp=1, similarity=0.36),
            Candidate("newer", "Polish copper kettle spout", timestamp=9, similarity=0.12),
        ]
        self.assertEqual(rank("boil water kettle", rows, min_similarity=0.6), ["relevant", "newer"])

    def test_rare_term_rescue_works_without_embeddings(self):
        rows = [Candidate(i, f"paper order {i}") for i in range(65)] + [Candidate(88, "vellum")]
        self.assertEqual(rank("paper order vellum", rows), [0, 1, 2, 3, 88])

    def test_recent_exact_code_outranks_older_embedded_matches(self):
        rows = [
            Candidate(i, f"Ref AB-23 quote {i}", timestamp=i, similarity=0.8, keyword_score=2.0)
            for i in range(5)
        ] + [
            Candidate(6, "The revised quote on AB-23", timestamp=100, similarity=0.0, keyword_score=1.0),
        ]
        self.assertEqual(rank("AB-23 quote", rows, recency=True), [6, 4, 3, 2, 1])
        self.assertEqual(rank("AB-23 quote", rows, recency=False), [0, 1, 2, 3, 4])

        tied = [
            Candidate("unembedded", "Ref AB-23 quote", timestamp=10, similarity=0.0),
            Candidate("embedded", "Other AB-23 quote", timestamp=10, similarity=0.8),
        ]
        self.assertEqual(rank("AB-23 quote", tied, recency=True), ["embedded", "unembedded"])
        self.assertEqual(rank("AB-23 quote", tied, recency=False), ["embedded", "unembedded"])

    def test_recent_name_match_outranks_older_embedded_name_match(self):
        rows = [
            Candidate(
                i, f"Northwind quote {i}", timestamp=i, similarity=0.8, keyword_score=2.0, name_match=True
            )
            for i in range(5)
        ] + [
            Candidate(
                6, "Revised Northwind quote", timestamp=100, similarity=0.0, keyword_score=1.0, name_match=True
            ),
        ]
        self.assertEqual(rank("Northwind quote", rows, recency=True), [6, 4, 3, 2, 1])
        self.assertEqual(rank("Northwind quote", rows, recency=False), [0, 1, 2, 3, 4])

        tied = [
            Candidate("unembedded", "Northwind quote A", timestamp=10, similarity=0.0, name_match=True),
            Candidate("embedded", "Northwind quote B", timestamp=10, similarity=0.8, name_match=True),
        ]
        self.assertEqual(rank("Northwind quote", tied, recency=True)[0], "embedded")
        self.assertEqual(rank("Northwind quote", tied, recency=False)[0], "embedded")
