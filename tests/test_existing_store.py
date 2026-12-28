from dataclasses import replace
import unittest

from examples.existing_store import Host, Passage, hybrid_search


class ExistingStoreTests(unittest.TestCase):
    def setUp(self):
        self.host = Host(
            {
                "a": Passage("fixture manual", 1, 0.9),
                "b": Passage("part PX-24", 2),
                "c": Passage("PX-24 private", 1, 1.0),
            },
            {"a", "b"},
        )
        self.query = "PX-24 manual"

    def test_only_eligible_candidates_reach_the_ranker(self):
        observed = []

        def capture(query, rows):
            observed.extend(rows)
            return hybrid_search(query, rows)

        hits = self.host.search(self.query, capture)
        self.assertEqual(observed, ["a", "b"])
        self.assertEqual(self.host.resolve(hits), ["part PX-24", "fixture manual"])

    def test_revocation_applies_before_display(self):
        hits = self.host.search(self.query, hybrid_search)
        self.host.allowed.remove("b")
        self.assertEqual(self.host.resolve(hits), ["fixture manual"])

    def test_removal_and_replacement_invalidate_old_hits(self):
        hits = self.host.search(self.query, hybrid_search)
        del self.host.records["a"]
        self.host.records["b"] = replace(self.host.records["b"], text="replacement", revision=3)
        self.assertEqual(self.host.resolve(hits), [])

    def test_unknown_or_later_authorized_ids_do_not_enter_results(self):
        hits = self.host.search(self.query, lambda query, rows: ["unknown", "c"])
        self.host.allowed.add("c")
        self.assertEqual(self.host.resolve(hits), [])

    def test_comparison_reports_counts_and_does_not_change_the_default(self):
        queries = iter([self.query, "manual", self.query])
        self.assertEqual(self.host.compare(queries), {"comparisons": 3, "different_orders_or_ids": 2})
        self.assertEqual(self.host.compare([]), {"comparisons": 0, "different_orders_or_ids": 0})
        self.assertEqual(self.host.resolve(self.host.search(self.query)), ["fixture manual", "part PX-24"])

    def test_fallback_respects_revocation(self):
        self.host.allowed.clear()
        self.assertEqual(self.host.search(self.query), [])
        self.assertEqual(self.host.search(self.query, hybrid_search), [])
