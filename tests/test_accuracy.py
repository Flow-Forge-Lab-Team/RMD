import unittest
from unittest.mock import Mock

from examples import accuracy
from rmd import Embedding, Hit, SQLiteIndex


class AccuracyTests(unittest.TestCase):
    def test_distinct_queries_and_disjoint_splits(self):
        def texts(corpora):
            queries = set()
            passages = set()
            for corpus in corpora:
                passages.update((*corpus.passages.values(), corpus.archived, corpus.restricted))
                for family, query, relevant in corpus.cases:
                    self.assertNotIn(query, queries)
                    queries.add(query)
                    self.assertTrue(set(relevant) <= corpus.passages.keys())
                    if family == "exact code":
                        self.assertRegex(query, r"^[A-Z]+-\d+$")
                        self.assertEqual([k for k, v in corpus.passages.items() if query in v.split()],
                                         list(relevant))
                    if family == "absent code":
                        self.assertFalse(any(query in v.split() for v in corpus.passages.values()))
            return queries, passages

        calibration, training = texts(accuracy.CALIBRATION)
        evaluation, held_out = texts(accuracy.EVALUATION)
        self.assertGreaterEqual(len(evaluation), 1000)
        self.assertTrue(calibration and calibration.isdisjoint(evaluation))
        self.assertTrue(training.isdisjoint(held_out))
        all_corpora = accuracy.CALIBRATION + accuracy.EVALUATION
        self.assertEqual(len({c.collection for c in all_corpora}), len(all_corpora))

    def test_offline_baseline(self):
        report = accuracy.report()
        self.assertIn("10 collections, 1130 queries", report)
        self.assertIn("overall: macro recall@5 99.57%, first-hit accuracy 687/700", report)
        self.assertIn("overall false positives: 248/430", report)
        self.assertIn("other collection false positives: 0/10", report)
        self.assertIn("forbidden hits: 0", report)
        for family in ("paraphrase", "near match", "exact code", "both locations", "absent code",
                       "missing attribute", "inactive", "out of scope", "other collection"):
            self.assertIn(family, report)

    def test_custom_embeddings_and_scope(self):
        corpus = accuracy.CALIBRATION[0]
        vector = Embedding("constant", (1,))
        embed = Mock(return_value=vector)
        with SQLiteIndex(":memory:") as index:
            accuracy.populate(index, corpus, embed)
            spy = Mock(wraps=index)
            total, families = accuracy.evaluate(spy, (corpus,), embed, 0.8)
        self.assertEqual(embed.call_count, len(corpus.passages) + 2 + len(corpus.cases))
        for call in spy.search.call_args_list:
            self.assertEqual(call.kwargs["eligible_ids"], (*corpus.passages, "old"))
            self.assertEqual(call.kwargs["query_embedding"], vector)
            self.assertEqual(call.kwargs["min_similarity"], 0.8)
        self.assertEqual((total.count, total.unanswerable, total.false_positives), (70, 43, 43))
        self.assertEqual(families["exact code"].first, 20)

    def test_checks_every_hit_by_collection_id_and_text(self):
        corpus, other = accuracy.EVALUATION[:2]
        key = next(iter(corpus.passages))
        first = Hit(corpus.collection, key, 1, corpus.passages[key], 0)
        index = Mock()
        for collection, source, text in (
            (other.collection, key, first.text),
            (corpus.collection, key, other.passages[key]),
            (corpus.collection, "private", corpus.restricted),
            (corpus.collection, "old", corpus.archived),
            (corpus.collection, "unknown", first.text),
        ):
            index.search.return_value = [first, Hit(collection, source, 2, text, 0)]
            with self.assertRaisesRegex(ValueError, "forbidden hit"):
                accuracy.evaluate(index, (corpus,))
