import unittest
from pathlib import Path
from unittest.mock import Mock

from examples import offline_quality as quality
from rmd import Hit, SQLiteIndex


class OfflineQualityTests(unittest.TestCase):
    def test_expected_report(self):
        expected = Path(quality.__file__).with_suffix(".txt").read_text()
        self.assertEqual(quality.report(), expected)

    def test_forbidden_hit_after_correct_hit(self):
        with SQLiteIndex(":memory:") as index:
            quality.populate(index)
            index.put("shop", "remote", "Red locker", timestamp=-1)
            with self.assertRaisesRegex(ValueError, "isolation: forbidden hit shop/remote"):
                quality.evaluate_retrieval(index)

    def test_wrong_collection_even_with_expected_id(self):
        index = Mock()
        index.search.return_value = [Hit("annex", "manual", 1, "Fix a bike", 0)]
        with self.assertRaisesRegex(ValueError, "annex/manual"):
            quality.evaluate_retrieval(index)

    def test_macro_recall_cutoff_and_first_hit(self):
        index = Mock()
        index.search.side_effect = [
            [Hit("shop", key, 1, key, 0) for key in "bacdef"],
            [],
            [Hit("shop", "g", 1, "g", 0)],
        ]
        cases = (
            quality.SearchCase("partial", "one", "f", ("a", "f")),
            quality.SearchCase("empty", "two", "x", ("x",)),
            quality.SearchCase("full", "three", "g", ("g",)),
        )
        result = quality.evaluate_retrieval(index, cases)
        self.assertIn("macro recall@5: 50.00% (3 queries)", result)
        self.assertIn("first-hit accuracy: 1/3 (33.33%)", result)

    def test_decisions_use_fixed_evidence_and_separate_denominators(self):
        caller = Mock(side_effect=quality.scripted)
        result = quality.evaluate_decisions(caller)
        self.assertEqual(caller.call_count, 4)
        self.assertEqual(caller.call_args_list[1].args[1], quality.DELIVERY)
        self.assertIn("answer paper (unsupported)", result)
        self.assertIn("abstain (invalid_decision)", result)
        self.assertIn("abstain (no_evidence)", result)
        self.assertIn("unsupported recommendations: 1/3 (33.33%)", result)
        self.assertIn("abstentions: 2/5 (40.00%)", result)

    def test_wrong_choice_and_incomplete_citations(self):
        def caller(query, evidence, as_of):
            if evidence == quality.DELIVERY:
                return {"recommendation": "clarify", "supporting_ids": ["email"]}
            return {"recommendation": "clarify", "supporting_ids": ["early"]}

        result = quality.evaluate_decisions(caller)
        self.assertIn("unsupported recommendations: 4/4 (100.00%)", result)

    def test_all_abstain(self):
        result = quality.evaluate_decisions(lambda *args: {"recommendation": "abstain"})
        self.assertIn("unsupported recommendations: 0/0 (n/a)", result)
        self.assertIn("abstentions: 5/5 (100.00%)", result)
