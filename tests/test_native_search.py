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
                ("café", {}), ("lamp!", {}), ("lamp", {"min_similarity": 0.5}),
                ("lamp", {"required_reference": "42"}), ("lamp", {"min_lexical_coverage": 1}),
            ]:
                self.assertEqual(index.search("lab", text, **filters)[0].source_id, "id")
            with self.assertRaises(FileNotFoundError):
                index.search("lab", "lamp")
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
        terms = "lamp ferry 17 gate 42 beam 910 shop".split()
        for i in range(650):
            vector = Embedding("v" if i % 13 else "other", tuple(rng.uniform(-1, 1) for _ in range(5)))
            text = " ".join(rng.choices(terms, k=rng.randrange(1, 6)))
            self.index.put("lab", str(i), text, timestamp=i % 5, embedding=vector if i % 3 else None,
                           status="draft" if i % 11 == 0 else "active")
        self.index.put("lab", "rare", "unique")
        self.index.put("outside", "hidden", "unique")
        before = self.db.read_bytes()
        with SQLiteIndex(self.db) as baseline:
            for i in range(80):
                vector = Embedding("v", tuple(rng.uniform(-1, 1) for _ in range(5))) if i % 3 else None
                ids = (None, [], ["1", "3", "18", "18", "rare"], list(map(str, range(550))), None)[i % 5]
                text = "unique" if i % 7 == 0 else " ".join(rng.choices(terms, k=i % 6))
                opts = dict(query_embedding=vector, recency=bool(i % 2), eligible_ids=ids)
                expected = baseline.search("lab", text, **opts)
                with patch("rmd.sqlite_index.rank", side_effect=AssertionError("unexpected fallback")):
                    self.assertEqual(self.index.search("lab", text, **opts), expected, i)
        self.assertEqual(self.db.read_bytes(), before)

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
