import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from examples import accuracy, calibrate
from examples.retrieval_eval import Scores
from rmd import Hit


class CalibrationTests(unittest.TestCase):
    def test_selects_on_calibration_only_with_quality_floors(self):
        def scores(index, corpora, encode, threshold, **options):
            self.assertIs(corpora, accuracy.CALIBRATION)
            if options.get("semantic_only"):
                return Scores(10, 9, 8, 10, 0 if threshold == 0.6 else 1), {}
            self.assertTrue(options["references"])
            if threshold != 0.6:
                return Scores(10, 8, 9, 10, 0), {}
            if options.get("coverage", 0) > 0.5:
                return Scores(10, 10, 7, 10, 0), {}
            return Scores(10, 9, 8, 10, 1 if options.get("coverage") == 0.5 else 4), {}

        with patch.object(calibrate, "evaluate", scores):
            self.assertEqual(calibrate.calibrate(None, None), (0.6, 0.6, 0.5))

    def test_reference_detection_depends_only_on_query(self):
        index = Mock()
        index.search.return_value = []
        corpus = accuracy.EVALUATION[0]
        accuracy.evaluate(index, (corpus,), references=True)
        filters = {call.args[1]: call.kwargs["required_reference"] for call in index.search.call_args_list}
        self.assertEqual(filters["BN-42"], "BN-42")
        self.assertEqual(filters["BN-72"], "BN-72")
        self.assertEqual(filters["lookup AP-42"], "AP-42")
        self.assertIsNone(filters["boat motor east"])

    def test_stable_overlap_reranking_preserves_recall(self):
        index = Mock()
        corpus = accuracy.CALIBRATION[0]
        ids = ["unit-43", "unit-42"]
        index.search.return_value = [Hit(corpus.collection, key, i, corpus.passages[key], 0)
                                     for i, key in enumerate(ids)]
        subset = replace(corpus, cases=(("near match", "cargo lift east", ("unit-42",)),
                                        ("tie", "cargo lift", ("unit-43",))))
        before, _ = accuracy.evaluate(index, (subset,))
        after, _ = accuracy.evaluate(index, (subset,), rerank=True)
        self.assertEqual((before.first, after.first), (1, 2))
        self.assertEqual(before.recall, after.recall)
