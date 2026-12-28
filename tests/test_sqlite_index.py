import sqlite3
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rmd import Embedding, Hit, SQLiteIndex, match


class SQLiteIndexTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "index.db"
        self.index = self.enterContext(SQLiteIndex(self.path))
        self.vector = Embedding("demo", (1, 0))

    def test_reopen_and_recheck_across_connections(self):
        revision = self.index.put("tools", "a", "saw", timestamp=9, embedding=self.vector)
        with SQLiteIndex(self.path) as other:
            hit, = other.search("tools", "cut", query_embedding=self.vector)
            self.assertEqual(hit, Hit("tools", "a", revision, "saw", 9))
            with self.assertRaises(FrozenInstanceError):
                hit.text = "changed"
            self.assertTrue(other.is_current(hit))
            self.index.remove("tools", "a")
            self.assertFalse(other.is_current(hit))
            self.assertEqual(other.search("tools", "saw", query_embedding=self.vector), [])
            self.index.put("tools", "a", "saw", timestamp=9, embedding=self.vector)
            self.assertFalse(other.is_current(hit))
        with self.assertRaises(sqlite3.ProgrammingError):
            other.search("tools", "saw")

    def test_scope_before_matching(self):
        for collection, key, status in [
            ("tools", "a", "active"),
            ("Tools", "a", "active"),
            ("tools", "b", "inactive"),
            ("tools", "c", "active"),
        ]:
            self.index.put(collection, key, "saw", embedding=self.vector, status=status)
        seen = []

        def capture(query, vector, rows, **kwargs):
            seen.extend(rows)
            return match(query, vector, seen, **kwargs)

        with patch("rmd.sqlite_index.match", capture):
            hits = self.index.search(
                "tools", "saw", eligible_ids=iter(["a", "b"]), query_embedding=self.vector
            )
        self.assertEqual([(item.source_id, emb) for item, emb in seen], [(hits[0], self.vector)])
        self.assertEqual((hits[0].collection, hits[0].source_id), ("tools", "a"))
        self.index.remove("tools", "a")
        self.assertEqual(self.index.search("Tools", "saw")[0].source_id, "a")

    def test_restrictions(self):
        self.index.put("tools", "a", "saw", embedding=self.vector)
        for ids in ([], iter(()), {"unknown"}):
            self.assertEqual(
                self.index.search("tools", "saw", eligible_ids=ids, query_embedding=self.vector), []
            )
        for ids in ("a", "", b"a"):
            with self.assertRaises(TypeError):
                self.index.search("tools", "saw", eligible_ids=ids)
        for collection in ("", " ", None, 1):
            with self.assertRaises(ValueError):
                self.index.search(collection, "saw")

    def test_replacement_discards_vector_and_text(self):
        self.index.put("tools", "a", "saw", embedding=self.vector)
        hit, = self.index.search("tools", "saw")
        self.index.put("tools", "a", "hammer")
        self.assertFalse(self.index.is_current(hit))
        self.assertEqual(self.index.search("tools", "saw", query_embedding=self.vector), [])
        new, = self.index.search("tools", "hammer")
        self.index.put("tools", "a", "hammer", status="archived", embedding=self.vector)
        self.assertFalse(self.index.is_current(new))
        self.assertEqual(self.index.search("tools", "hammer", query_embedding=self.vector), [])

    def test_spaces_and_dimensions(self):
        self.index.put("tools", "a", "saw", embedding=self.vector)
        other = Embedding("other", (1,))
        self.index.put("tools", "b", "hammer", embedding=other)
        hits = self.index.search("tools", "saw", query_embedding=other)
        self.assertEqual([hit.source_id for hit in hits], ["b", "a"])
        wrong = Embedding("demo", (1,))
        with self.assertRaises(ValueError):
            self.index.search("tools", "", query_embedding=wrong)
        with self.assertRaises(ValueError):
            self.index.put("tools", "a", "changed", embedding=wrong)
        self.assertEqual(self.index.search("tools", "saw")[0].text, "saw")
        self.assertEqual(self.index.search("tools", "", query_embedding=wrong, eligible_ids=["b"]), [])

    def test_failed_write_rolls_back_passage_and_space(self):
        self.index.put("tools", "a", "saw", embedding=self.vector)
        hit, = self.index.search("tools", "saw")
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        db.execute("""CREATE TRIGGER fail AFTER INSERT ON rmd_passages
                      BEGIN SELECT RAISE(FAIL, 'write failed'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.index.put("tools", "a", "hammer", embedding=Embedding("next", (1,)))
        self.assertTrue(self.index.is_current(hit))
        self.assertEqual(self.index.search("tools", "", query_embedding=self.vector), [hit])
        db.execute("DROP TRIGGER fail")
        self.index.put("tools", "a", "hammer", embedding=Embedding("next", (1, 0)))

    def test_recency_and_keyword_only(self):
        self.index.put("tools", "a", "small saw", timestamp=1)
        self.index.put("tools", "b", "large saw", timestamp=2)
        self.assertEqual(self.index.search("tools", "saw")[0].source_id, "b")
        self.assertEqual(self.index.search("tools", "saw", recency=False)[0].source_id, "a")
