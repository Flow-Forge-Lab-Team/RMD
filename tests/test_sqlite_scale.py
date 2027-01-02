import unittest
from unittest.mock import patch

from examples.sqlite_scale import benchmark, measure
from rmd import Hit


class ScaleTests(unittest.TestCase):
    def test_fixed_seed_and_scope(self):
        report = benchmark(100, 2)
        self.assertEqual(report["one"]["ids"], ["0"])
        self.assertEqual(report["keyword"]["ids"], ["0"])
        self.assertEqual(report["full"]["ids"], ["43", "28", "87", "19", "42"])
        self.assertTrue(all(int(key) < 10 for key in report["tenth"]["ids"]))
        self.assertGreater(report["database_bytes"], 0)
        batched = benchmark(100, 2, batch=True, min_similarity=0.5)
        self.assertEqual(batched["full"]["ids"], report["full"]["ids"])
        self.assertEqual(batched["keyword"]["ids"], ["0"])

    def test_warmup_excluded_and_nearest_rank(self):
        with patch("examples.sqlite_scale.perf_counter", side_effect=[0, 10, 11, 12, 13, 16]):
            result = measure(lambda: [], [], 2)
        self.assertEqual(result, {"ids": [], "p50_ms": 2000, "p95_ms": 3000})

    def test_rejects_wrong_order_or_collection(self):
        a = Hit("lab", "a", 1, "one", 0)
        b = Hit("lab", "b", 2, "two", 0)
        other = Hit("other", "a", 3, "one", 0)
        for hits in ([b, a], [other, b], [a]):
            with self.assertRaises(ValueError):
                measure(lambda: hits, ["a", "b"], 1)
