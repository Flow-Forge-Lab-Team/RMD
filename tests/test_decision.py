import unittest
from datetime import date
from unittest.mock import Mock

from rmd import Abstention, Candidate, Evidence, Recommendation, decide, rank


QUERY = "How should invoices be delivered?"
TODAY = date(2026, 5, 1)
PAPER = Evidence("paper", "Send invoices by post.")
EMAIL = Evidence("email", "Send invoices by email.")
FUTURE = Evidence("later", "Use the portal for invoices.", date(2026, 6, 1))


class DecisionTests(unittest.TestCase):
    def test_conflict_preserves_selected_rank_order(self):
        records = {item.source_id: item for item in (EMAIL, PAPER)}
        ids = rank(QUERY, [Candidate(key, item.text) for key, item in records.items()])
        self.assertEqual(ids, ["email", "paper"])
        callback = Mock(return_value={"recommendation": "clarify", "supporting_ids": ids})
        result = decide(QUERY, (records[key] for key in ids), as_of=TODAY, decision_fn=callback)
        callback.assert_called_once_with(QUERY, (EMAIL, PAPER), TODAY)
        self.assertEqual(result, Recommendation("clarify", ("email", "paper")))
        self.assertEqual(records, {"email": EMAIL, "paper": PAPER})

    def test_future_instruction_is_excluded_until_effective(self):
        callback = Mock(return_value={"recommendation": "answer", "supporting_ids": ["later"]})
        evidence = [FUTURE, PAPER]
        result = decide(QUERY, evidence, as_of=TODAY, decision_fn=callback)
        callback.assert_called_once_with(QUERY, (PAPER,), TODAY)
        self.assertEqual(result, Abstention("invalid_decision"))
        result = decide(QUERY, evidence, as_of=date(2026, 6, 1), decision_fn=callback)
        self.assertEqual(result, Recommendation("answer", ("later",)))

    def test_no_applicable_evidence_skips_callback(self):
        callback = Mock()
        for evidence in ([], [FUTURE]):
            result = decide(QUERY, evidence, as_of=TODAY, decision_fn=callback)
            self.assertEqual(result, Abstention("no_evidence"))
        callback.assert_not_called()

    def test_unavailable(self):
        self.assertEqual(decide(QUERY, [PAPER], as_of=TODAY), Abstention("unavailable"))
        callback = Mock(side_effect=TimeoutError)
        result = decide(QUERY, [PAPER], as_of=TODAY, decision_fn=callback)
        self.assertEqual(result, Abstention("unavailable"))
        callback.assert_called_once()

    def test_explicit_abstention(self):
        callback = Mock(return_value={"recommendation": "abstain"})
        result = decide(QUERY, [PAPER], as_of=TODAY, decision_fn=callback)
        self.assertEqual(result, Abstention("declined"))

    def test_rejects_ambiguous_or_empty_evidence(self):
        callback = Mock()
        for evidence in ([PAPER, PAPER], [Evidence(" ", "text")], [Evidence("id", " ")], [Evidence("id", 123)]):
            with self.assertRaises(ValueError):
                decide(QUERY, evidence, as_of=TODAY, decision_fn=callback)
        from datetime import datetime
        with self.assertRaises(TypeError):
            decide(QUERY, [PAPER], as_of=datetime(2026, 5, 1), decision_fn=callback)
        callback.assert_not_called()

    def test_rejects_malformed_or_unsupported_decisions(self):
        valid = {"recommendation": "answer", "supporting_ids": ["paper"]}
        for response in (
            None,
            "Send by post.",
            {},
            {"recommendation": "answer"},
            {**valid, "text": "Send by post."},
            {**valid, "action": "send"},
            {**valid, "recommendation": "send"},
            {**valid, "recommendation": "abstain"},
            {**valid, "recommendation": []},
            *({**valid, "supporting_ids": ids} for ids in (
                [], "paper", None, [True], [[]], ["paper", "paper"], ["paper", "unknown"]
            )),
        ):
            with self.subTest(response=response):
                callback = Mock(return_value=response)
                result = decide(QUERY, [PAPER, EMAIL], as_of=TODAY, decision_fn=callback)
                self.assertEqual(result, Abstention("invalid_decision"))
