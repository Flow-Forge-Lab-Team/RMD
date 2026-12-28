import json
import unittest

from examples.decision_quality import AS_OF, CASES, evaluate, first_passage


class DecisionQualityTests(unittest.TestCase):
    def test_baseline(self):
        report = evaluate(first_passage)
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertEqual(report, evaluate(first_passage))
        self.assertEqual(report["overall"], {
            "cases": 24, "correct": 5, "invalid_responses": 0, "unavailable": 0,
            "false_abstentions": 0, "unsupported_recommendations": 18,
            "incomplete_citations": 1,
        })
        families = report["by_family"]
        self.assertEqual(set(families), {
            "current", "obsolete", "conflicting", "future", "ambiguous", "irrelevant",
        })
        for group in families.values():
            self.assertEqual(group["cases"], 4)
            self.assertEqual(sum(group.values()) - group["cases"], 4)
        for key, total in report["overall"].items():
            self.assertEqual(sum(group[key] for group in families.values()), total)
        self.assertEqual(families["current"]["incomplete_citations"], 1)
        self.assertEqual(families["obsolete"]["unsupported_recommendations"], 3)

    def test_filtered_inputs_and_reversed_citations(self):
        labels = {case.query: case for case in CASES}
        seen = []

        def labelled(query, evidence, as_of):
            seen.append((query, evidence, as_of))
            case = labels[query]
            if case.choice == "abstain":
                return {"recommendation": "abstain"}
            return {"recommendation": case.choice, "supporting_ids": list(reversed(case.support))}

        self.assertEqual(evaluate(labelled)["overall"]["correct"], 24)
        self.assertEqual(len(seen), len(CASES))
        for case, (query, evidence, as_of) in zip(CASES, seen):
            self.assertEqual((query, as_of), (case.query, AS_OF))
            self.assertIn(len(evidence), (1, 2))
            self.assertEqual(evidence, tuple(
                item for item in case.evidence if item.effective_from is None or item.effective_from <= AS_OF
            ))
            self.assertEqual(len(evidence) < len(case.evidence), case.family == "future")

    def test_declines(self):
        report = evaluate(lambda *_: {"recommendation": "abstain"})
        self.assertEqual(report["overall"]["false_abstentions"], 18)
        self.assertEqual(report["overall"]["correct"], 6)
        self.assertEqual(report["by_family"]["irrelevant"]["false_abstentions"], 0)

    def test_invalid_and_unavailable_are_distinct(self):
        def failing(*args):
            raise RuntimeError

        invalid = evaluate(lambda *_: {"recommendation": "answer", "supporting_ids": ["missing"]})
        self.assertEqual(invalid["overall"]["invalid_responses"], 24)
        self.assertEqual(evaluate(failing)["overall"]["unavailable"], 24)

    def test_partial_and_extra_support(self):
        def clarify(query, evidence, as_of):
            return {"recommendation": "clarify", "supporting_ids": [evidence[0].source_id]}

        def answer(query, evidence, as_of):
            return {"recommendation": "answer", "supporting_ids": [e.source_id for e in evidence]}

        self.assertEqual(evaluate(clarify)["by_family"]["conflicting"]["incomplete_citations"], 4)
        self.assertEqual(evaluate(answer)["by_family"]["current"]["unsupported_recommendations"], 1)
