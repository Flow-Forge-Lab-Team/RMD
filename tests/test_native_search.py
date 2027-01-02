import json
import os
import subprocess
import unittest
from dataclasses import asdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rmd import Embedding, SQLiteIndex


class NativeSelection(unittest.TestCase):
    def test_optional_search(self):
        path = Path(self.enterContext(TemporaryDirectory()))
        missing = path / "missing"
        with SQLiteIndex(path / "index.db", search_binary=missing) as index:
            index.put("lab", "id", "café lamp 42")
            self.assertEqual(index.search("lab", "lamp", eligible_ids=[]), [])
            for text, filters in [
                ("café", {}), ("lamp", {"required_reference": "café"}),
            ]:
                self.assertEqual(index.search("lab", text, **filters)[0].source_id, "id")
            for text, filters in [
                ("lamp", {}), ("lamp!", {}), ("lamp", {"min_similarity": 0.5}),
                ("lamp", {"required_reference": "42"}), ("lamp", {"min_lexical_coverage": 1}),
            ]:
                with self.assertRaises(FileNotFoundError):
                    index.search("lab", text, **filters)
        with SQLiteIndex(":memory:", search_binary=missing) as index:
            index.put("lab", "id", "lamp")
            self.assertEqual(index.search("lab", "lamp")[0].source_id, "id")


@unittest.skipUnless(os.environ.get("RMD_SEARCH"), "Set RMD_SEARCH to the installed executable")
class InstalledSearch(unittest.TestCase):
    def setUp(self):
        self.binary = os.environ["RMD_SEARCH"]
        self.db = Path(self.enterContext(TemporaryDirectory())) / "index.db"
        self.index = self.enterContext(SQLiteIndex(self.db, search_binary=self.binary))

    def test_search_matches_python(self):
        rng = Random(432)
        terms = "lamp ferry 17 gate 42 beam 910 shop local-first read-only BN-42 BN-24 BN-42/A REV.12 LOT/7".split()
        rows = []
        for i in range(650):
            vector = Embedding("v" if i % 13 else "other", tuple(rng.uniform(-1, 1) for _ in range(5)))
            text = " ".join(rng.choices(terms, k=rng.randrange(1, 6)))
            if i % 19 == 0:
                text = f"({text})."
            rows.append((
                str(i), text, i % 5, "draft" if i % 11 == 0 else "active",
                vector if i % 3 else None,
            ))
        rows.append(("rare", "unique"))
        self.index.put_many("lab", rows)
        self.index.put("outside", "hidden", "unique")
        before = self.db.read_bytes()
        with SQLiteIndex(self.db) as baseline:
            for i in range(120):
                vector = Embedding("v", tuple(rng.uniform(-1, 1) for _ in range(5))) if i % 3 else None
                ids = (None, [], ["1", "3", "18", "18", "rare"], list(map(str, range(550))), None)[i % 5]
                text = "unique" if i % 7 == 0 else " ".join(rng.choices(terms + ["BN-99", "AP-42"], k=i % 6))
                if i % 11 == 0 and text:
                    text = f"Check ({text})?"
                opts = dict(
                    query_embedding=vector,
                    recency=bool(i % 2),
                    eligible_ids=ids,
                    min_similarity=(0, 0.3, 0.7)[i % 3],
                    required_reference=(None, None, None, "BN-42", "BN-42/A", "REV.12", "BN-99")[i % 7],
                    min_lexical_coverage=(0, 0, 0.5, 1.0)[i % 4],
                )
                expected = baseline.search("lab", text, **opts)
                with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                    self.assertEqual(self.index.search("lab", text, **opts), expected, i)
        self.assertEqual(self.db.read_bytes(), before)

    def test_high_dim_vector_and_edge_parity_matches_python(self):
        rng = Random(991)
        exact_rows = []
        queries_exact = []
        for s in range(40):
            base = [rng.uniform(-1, 1) for _ in range(384)]
            near = [v + rng.uniform(-1e-6, 1e-6) for v in base]
            exact_rows.append((f"exact-{s}", f"note exact {s}", 1, "active", Embedding("d384", tuple(base))))
            exact_rows.append((f"near-{s}", f"note near {s}", 2, "active", Embedding("d384", tuple(near))))
            queries_exact.append(Embedding("d384", tuple(base)))
        shared_vec = Embedding("d384", tuple(rng.uniform(-1, 1) for _ in range(384)))
        for s in range(20):
            exact_rows.append((f"shared-{s}", f"shared passage {s}", s % 5, "active", shared_vec))
        self.index.put_many("vec", exact_rows)
        self.index.put_many("codes", [
            (f"r{i}", f"RF-{i}") for i in range(5)
        ] + [("split", "oak RF 4"), ("hf1", "local-first journal"), ("hf2", "local cache")])
        with SQLiteIndex(self.db) as baseline:
            for recency in (True, False):
                for s, qvec in enumerate(queries_exact):
                    scope = [f"exact-{s}", f"near-{s}"]
                    expected = baseline.search("vec", "unrelated", query_embedding=qvec, eligible_ids=scope, recency=recency)
                    with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                        actual = self.index.search("vec", "unrelated", query_embedding=qvec, eligible_ids=scope, recency=recency)
                    self.assertEqual(actual, expected, (recency, s))
                for s in range(20):
                    qvec = Embedding("d384", tuple(rng.uniform(-1, 1) for _ in range(384)))
                    scope = [f"shared-{i}" for i in range(20)]
                    expected = baseline.search("vec", f"passage {s}", query_embedding=qvec, eligible_ids=scope, recency=recency)
                    with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                        actual = self.index.search("vec", f"passage {s}", query_embedding=qvec, eligible_ids=scope, recency=recency)
                    self.assertEqual(actual, expected, ("shared", recency, s))
            for query, cov in (("RF-0 RF-1 RF-2 RF-3 RF-4 oak", 0), ("local-first", 0), ("local-first", 1)):
                expected = baseline.search("codes", query, min_lexical_coverage=cov)
                with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                    actual = self.index.search("codes", query, min_lexical_coverage=cov)
                self.assertEqual(actual, expected, (query, cov))

    def test_identical_vector_unit_cutoff_and_coverage_rescue_parity(self):
        rng = Random(991)
        pairs = [(2, 11), (1, 9), (3, 27)] + [
            tuple(rng.uniform(-1, 1) for _ in range(384)) for _ in range(100)
        ]
        self.index.put_many("u2", [(f"s{i}", f"pair {i}", 0, "active", Embedding("d2", v)) for i, v in enumerate(pairs[:3])])
        self.index.put_many("u384", [(f"v{i}", f"vec {i}", 0, "active", Embedding("d384", v)) for i, v in enumerate(pairs[3:])])
        self.index.put_many("cov", [
            ("m1", "misc one", 0, "active", Embedding("d2", (1.0, 0.0))),
            ("m2", "misc two", 0, "active", Embedding("d2", (0.99, 0.14))),
            ("m3", "misc three", 0, "active", Embedding("d2", (0.97, 0.24))),
            ("n1", "11 22 note", 0, "active", Embedding("d2", (0.95, 0.31))),
            ("a1", "alpha", 0, "active", Embedding("d2", (0.93, 0.36))),
            ("t1", "33 11"),
        ])
        with SQLiteIndex(self.db) as baseline:
            for i, v in enumerate(pairs[:3]):
                q = Embedding("d2", v)
                expected = baseline.search("u2", "", query_embedding=q, eligible_ids=[f"s{i}"], min_similarity=1)
                with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                    actual = self.index.search("u2", "", query_embedding=q, eligible_ids=[f"s{i}"], min_similarity=1)
                self.assertEqual([h.source_id for h in actual], [f"s{i}"])
                self.assertEqual(actual, expected)
            for i, v in enumerate(pairs[3:]):
                q = Embedding("d384", v)
                expected = baseline.search("u384", "", query_embedding=q, eligible_ids=[f"v{i}"], min_similarity=1)
                with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                    actual = self.index.search("u384", "", query_embedding=q, eligible_ids=[f"v{i}"], min_similarity=1)
                self.assertEqual([h.source_id for h in actual], [f"v{i}"])
                self.assertEqual(actual, expected)
            q_cov = Embedding("d2", (1.0, 0.0))
            expected = baseline.search("cov", "alpha 11 22 33", query_embedding=q_cov, min_lexical_coverage=0.5)
            with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                actual = self.index.search("cov", "alpha 11 22 33", query_embedding=q_cov, min_lexical_coverage=0.5)
            self.assertEqual(actual, expected)
            self.assertIn("a1", [h.source_id for h in actual])

    def test_recent_unembedded_exact_code_parity(self):
        qvec = Embedding("d2", (1.0, 0.0))
        sim_08 = Embedding("d2", (0.8, 0.6))
        self.index.put_many("refs", [
            (str(i), f"Ref AB-23 quote {i}", i, "active", sim_08) for i in range(5)
        ] + [
            ("6", "The revised quote on AB-23", 100, "active", None),
        ])
        self.index.put_many("tied", [
            ("unembedded", "Ref AB-23 quote", 10, "active", None),
            ("embedded", "Other AB-23 quote", 10, "active", sim_08),
        ])
        self.index.put_many("subthresh", [
            ("relevant", "Clean brass kettle lid", 1, "active", Embedding("d2", (0.36, 0.932952303175248))),
            ("newer", "Polish copper kettle spout", 9, "active", Embedding("d2", (0.12, 0.9927738916792685))),
        ])
        with SQLiteIndex(self.db) as baseline:
            for col, query, opts, expected_ids in (
                ("refs", "AB-23 quote", dict(query_embedding=qvec, recency=True), ["6", "4", "3", "2", "1"]),
                ("refs", "AB-23 quote", dict(query_embedding=qvec, recency=False), ["0", "1", "2", "3", "4"]),
                ("tied", "AB-23 quote", dict(query_embedding=qvec, recency=True), ["embedded", "unembedded"]),
                ("tied", "AB-23 quote", dict(query_embedding=qvec, recency=False), ["embedded", "unembedded"]),
                ("subthresh", "boil water kettle", dict(query_embedding=qvec, min_similarity=0.6, recency=True),
                 ["relevant", "newer"]),
            ):
                expected = baseline.search(col, query, **opts)
                self.assertEqual([h.source_id for h in expected], expected_ids, (col, opts))
                with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                    actual = self.index.search(col, query, **opts)
                self.assertEqual(actual, expected, (col, opts))

    def test_fallback_and_refresh(self):
        index = self.index
        index.put("lab", "a", "lamp", embedding=Embedding("v", (1, 0)))
        hit, = index.search("lab", "lamp")
        index.put("lab", "a", "café")
        self.assertFalse(index.is_current(hit))
        self.assertEqual(index.search("lab", "cafe")[0].text, "café")
        index.put("lab", "a", "light", embedding=Embedding("v", (1, 0)))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            index.search("lab", "lamp", query_embedding=Embedding("v", (1, 2, 3)))
        self.assertEqual(index.search("lab", "light")[0].source_id, "a")
        index.remove("lab", "a")
        self.assertEqual(index.search("lab", "light"), [])

    def test_standalone_scope(self):
        self.index.put("lab", "a", "lamp")
        self.index.put("lab", "b", "lamp 2")
        spec = dict(collection="lab", text="lamp", recency=True)
        inputs = [dict(spec, eligible_ids=ids) for ids in ([], ["a"], None)]
        output = subprocess.run([self.binary, self.db], input="".join(json.dumps(q) + "\n" for q in inputs),
                                text=True, capture_output=True, check=True)
        with SQLiteIndex(self.db) as baseline:
            for q, line in zip(inputs, output.stdout.splitlines(), strict=True):
                expected = baseline.search("lab", "lamp", eligible_ids=q["eligible_ids"])
                self.assertEqual(json.loads(line), [asdict(h) for h in expected])
        bad = subprocess.run([self.binary, self.db], input=json.dumps(dict(spec, eligible=[])) + "\n",
                             text=True, capture_output=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(bad.stdout, "")

    def test_version_mismatch_surfaces_diagnostic(self):
        import sqlite3
        from rmd._native import NativeSearch

        v2 = self.db.with_name("v2.db")
        db = sqlite3.connect(v2)
        db.execute("PRAGMA user_version = 2")
        db.commit()
        db.close()
        client = NativeSearch(self.binary, str(v2))
        self.addCleanup(client.close)
        with self.assertRaisesRegex(RuntimeError, "version 3"):
            client.search("lab", "lamp", None, None, True)
        utf16 = self.db.with_name("utf16.db")
        db = sqlite3.connect(utf16)
        db.execute("PRAGMA encoding = 'UTF-16le'")
        db.execute("CREATE TABLE t (x INTEGER)")
        db.commit()
        db.close()
        client2 = NativeSearch(self.binary, str(utf16))
        self.addCleanup(client2.close)
        with self.assertRaisesRegex(RuntimeError, "UTF-8"):
            client2.search("lab", "lamp", None, None, True)
