import unittest
from pathlib import Path
from unittest.mock import Mock

from examples import retrieval_eval as bench
from rmd import Hit, SQLiteIndex


class RetrievalEvalTests(unittest.TestCase):
    def test_expected_report(self):
        expected = Path(bench.__file__).with_suffix(".txt").read_text()
        self.assertEqual(bench.report(), expected)

    def test_split_and_labels(self):
        calibration = bench.CALIBRATION
        queries = {query for _, query, _ in calibration.cases}
        for corpus in bench.EVALUATION:
            self.assertNotEqual(corpus.collection, calibration.collection)
            self.assertTrue(set(corpus.passages.values()).isdisjoint(calibration.passages.values()))
            for family, query, relevant in corpus.cases:
                self.assertNotIn(query, queries)
                self.assertEqual(family == "unanswerable", not relevant)
                self.assertTrue(set(relevant) <= corpus.passages.keys())

    def test_calibration_only_searches_depot(self):
        with SQLiteIndex(":memory:") as index:
            bench.populate(index, bench.CALIBRATION)
            spy = Mock(wraps=index)
            self.assertEqual(bench.calibrate(spy), 0.6)
            self.assertEqual({call.args[0] for call in spy.search.call_args_list}, {"depot"})

    def test_same_scope_and_independent_channels(self):
        corpus = bench.EVALUATION[0]
        for mode in ("keyword", "semantic-only", "hybrid"):
            index = Mock()
            index.search.return_value = []
            bench.evaluate(index, (corpus,), mode, 0.6)
            for call, (_, query, _) in zip(index.search.call_args_list, corpus.cases, strict=True):
                self.assertEqual(call.args, (corpus.collection, "" if mode == "semantic-only" else query))
                self.assertEqual(call.kwargs["eligible_ids"], (*corpus.passages, "old"))
                vector = None if mode == "keyword" else bench.embed(query)
                self.assertEqual(call.kwargs["query_embedding"], vector)
                self.assertEqual(call.kwargs["min_similarity"], 0.6)

    def test_forbidden_after_relevant_hit(self):
        index = Mock()
        first = Hit("harbor", "engine", 1, "Repair boat motor", 0)
        for collection, key in (("summit", "engine"), ("harbor", "private"), ("harbor", "old")):
            index.search.return_value = [first, Hit(collection, key, 2, "other", 0)]
            with self.assertRaisesRegex(ValueError, f"forbidden hit {collection}/{key}"):
                bench.evaluate(index, bench.EVALUATION, "hybrid", 0.6)

    def test_reused_id_cannot_hide_cross_collection_text(self):
        index = Mock()
        text = bench.EVALUATION[1].passages["route"]
        index.search.return_value = [Hit("harbor", "route", 1, text, 0)]
        with self.assertRaisesRegex(ValueError, "forbidden hit harbor/route"):
            bench.evaluate(index, bench.EVALUATION[:1], "hybrid", 0.6)

    def test_duplicate_text(self):
        index = Mock()
        index.search.return_value = [Hit("harbor", key, 1, "Stow spare anchor", 0) for key in ("original", "copy")]
        with self.assertRaisesRegex(ValueError, "duplicate text"):
            bench.evaluate(index, bench.EVALUATION, "keyword", 0)

    def test_macro_cutoff_and_false_positive_denominators(self):
        scores = bench.Scores()
        scores.add(["x", "a", "a", "y", "z", "b"], ("a", "b"))
        scores.add(["d"], ("d",))
        scores.add([], ("e",))
        scores.add(["a", "b"], ())
        scores.add([], ())
        self.assertEqual(scores.summary(), "macro recall@5 50.00%, first-hit accuracy 1/3 (33.33%)")
        self.assertEqual((scores.false_positives, scores.unanswerable), (1, 2))
