import subprocess
import sys
import unittest
from datetime import date
from unittest.mock import Mock

from rmd import Abstention, Candidate, Evidence, Recommendation, decide, rank
from rmd.jev import jev_decision


TODAY = date(2026, 5, 1)
QUERY = "Where are returns accepted?"
FIRST = Evidence("dock-a", "Returns accepted at A.", TODAY)
SECOND = Evidence("dock-b", "Returns accepted at B.")
FUTURE = Evidence("dock-c", "Returns accepted at C.", date(2026, 6, 1))


def choice(value):
    return {"type": "choice", "choice": value, "confidence": 0.9}


def advice(transport, evidence=(FIRST, SECOND)):
    return decide(QUERY, evidence, as_of=TODAY, decision_fn=jev_decision(transport))


class JevTests(unittest.TestCase):
    def test_only_eligible_passages_are_aliased_in_rank_order(self):
        transport = Mock(return_value={"recommendation": choice("answer"), "e1": choice("answer")})
        self.assertEqual(advice(transport, [FUTURE, FIRST]), Recommendation("answer", ("dock-a",)))
        transport.assert_called_once()
        request, = transport.call_args.args
        self.assertEqual(set(request), {"state", "questions"})
        self.assertEqual(request["state"], {
            "query": QUERY,
            "as_of": TODAY.isoformat(),
            "evidence": {"e1": {"text": FIRST.text, "effective_from": TODAY.isoformat()}},
        })
        questions = request["questions"]
        self.assertEqual(set(questions), {"recommendation", "e1"})
        for question in questions.values():
            self.assertEqual(question["type"], "choice")
            self.assertTrue(question["instructions"])
        self.assertEqual(set(questions["recommendation"]["criteria"]), {"answer", "clarify", "abstain"})
        self.assertEqual(set(questions["e1"]["criteria"]), {"answer", "clarify", "omit"})
        self.assertNotIn(FIRST.source_id, str(request))
        self.assertEqual(advice(transport, [SECOND]), Recommendation("answer", ("dock-b",)))

    def test_conflict_and_partial_support(self):
        transport = Mock(return_value={
            "e2": choice("clarify"), "recommendation": choice("clarify"), "e1": choice("clarify"),
        })
        self.assertEqual(advice(transport), Recommendation("clarify", ("dock-a", "dock-b")))
        transport.return_value["e1"] = choice("omit")
        self.assertEqual(advice(transport), Recommendation("clarify", ("dock-b",)))

    def test_decline(self):
        transport = Mock(return_value={"recommendation": choice("abstain"), "e1": choice("omit")})
        self.assertEqual(advice(transport, [FIRST]), Abstention("declined"))

    def test_invalid_answers(self):
        answer = choice("answer")
        for answers in (
            None,
            {"answers": {"recommendation": answer, "e1": answer}},
            {"recommendation": answer},
            {"e1": answer},
            {"recommendation": answer, "dock-a": answer},
            {"recommendation": answer, "e1": answer, "e2": answer},
            {"recommendation": answer, "e1": choice("dock-c")},
            {"recommendation": answer, "e1": choice("omit")},
            {"recommendation": answer, "e1": choice("clarify")},
            {"recommendation": choice("abstain"), "e1": answer},
            {"recommendation": choice("unknown"), "e1": choice("unknown")},
            {"recommendation": answer, "e1": {"type": "score", "choice": "answer"}},
            {"recommendation": answer, "e1": choice([])},
            {"recommendation": answer, "e1": None},
        ):
            with self.subTest(answers=answers):
                result = advice(Mock(return_value=answers), [FIRST, FUTURE])
                self.assertEqual(result, Abstention("invalid_decision"))

    def test_optional_import_and_ranking(self):
        subprocess.run([sys.executable, "-c", "import rmd, sys; assert 'rmd.jev' not in sys.modules"],
                       check=True)
        transport = Mock()
        jev_decision(transport)
        self.assertEqual(rank(QUERY, [Candidate("a", FIRST.text)]), ["a"])
        self.assertIsNone(jev_decision(None))
        self.assertEqual(advice(None), Abstention("unavailable"))
        self.assertEqual(advice(transport, [FUTURE]), Abstention("no_evidence"))
        transport.assert_not_called()

    def test_host_failure_or_exhausted_allowance(self):
        for error in (ConnectionError(), PermissionError("allowance exhausted")):
            transport = Mock(side_effect=error)
            self.assertEqual(advice(transport), Abstention("unavailable"))
            transport.assert_called_once()

    def test_mutating_request_questions_cannot_admit_unknown_answers(self):
        def mutate(request):
            request["questions"]["extra"] = {"type": "choice", "instructions": "x", "criteria": {}}
            return {
                "recommendation": choice("answer"),
                "e1": choice("answer"),
                "extra": choice("answer"),
            }

        self.assertEqual(advice(mutate, [FIRST]), Abstention("invalid_decision"))

    def test_response_keys_follow_original_evidence_after_transport_cleanup(self):
        def clear(request):
            request["questions"].clear()
            return {"recommendation": choice("answer"), "e1": choice("answer")}

        def omit(request):
            request["questions"].pop("e1")
            return {"recommendation": choice("answer")}

        self.assertEqual(advice(clear, [FIRST]), Recommendation("answer", ("dock-a",)))
        self.assertEqual(advice(omit, [FIRST]), Abstention("invalid_decision"))
