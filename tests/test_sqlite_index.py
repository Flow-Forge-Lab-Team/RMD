import sqlite3
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rmd import Embedding, Hit, RevisionConflict, SQLiteIndex, match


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

    def test_small_selection_only_decodes_eligible_rows(self):
        self.index.put("tools", "outside", "excluded", embedding=self.vector)
        self.index.put("tools", "a", "saw")
        decoded = []

        def decode(value):
            decoded.append(value)
            return value.decode()

        self.index._db.text_factory = decode
        hits = self.index.search("tools", "saw", eligible_ids=["a"], query_embedding=self.vector)
        self.assertEqual([h.source_id for h in hits], ["a"])
        self.assertEqual(decoded, [b"a", b"saw"])

    def test_selection_order_duplicates_and_parameter_limit(self):
        keys = ["z", "a", "x') OR 1=1 --", "é"]
        for key in keys:
            for collection in ("tools", "reference"):
                self.index.put(collection, key, f"saw {key}", embedding=self.vector)
        self.index.put("tools", "other", "saw extra", timestamp=10, embedding=self.vector)
        selected = [*reversed(keys), "z", "missing"]
        for vector in (None, self.vector):
            expected = self.index.search("reference", "saw", query_embedding=vector)
            for limit in (100, 5):
                self.index._db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, limit)
                hits = self.index.search(
                    "tools", "saw", eligible_ids=iter(selected), query_embedding=vector
                )
                self.assertEqual([h.source_id for h in hits], [h.source_id for h in expected])
                self.assertEqual([h.source_id for h in hits], keys)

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

    def test_conditional_writes_preserve_a_concurrent_correction(self):
        revision = self.index.put("tools", "guide", "old manual")
        hit, = self.index.search("tools", "manual")
        self.assertTrue(self.index.is_current(hit))
        with SQLiteIndex(self.path) as other:
            updated = other.put(
                "tools", "guide", "new manual", embedding=self.vector, expected_revision=revision
            )
            with self.assertRaises(RevisionConflict) as error:
                self.index.put(
                    "tools", "guide", "lost update", expected_revision=revision,
                    embedding=Embedding("alternate", (1,)),
                )
            self.assertNotIn("manual", str(error.exception))
            with self.assertRaises(RevisionConflict):
                self.index.remove("tools", "guide", expected_revision=revision)
            current, = other.search("tools", "instructions", query_embedding=self.vector)
            self.assertEqual((current.revision, current.text), (updated, "new manual"))
            other.put("tools", "part", "lamp", embedding=Embedding("alternate", (1, 0)))
            self.index.remove("tools", "guide", expected_revision=updated)
            self.assertFalse(other.is_current(current))

    def test_expected_revision_is_scoped_and_never_reused(self):
        revision = self.index.put("tools", "guide", "manual")
        self.index.put("other", "guide", "manual")
        self.index.put("tools", "different", "manual")
        self.index.remove("tools", "guide")
        for collection, key in (("tools", "guide"), ("other", "guide"), ("tools", "different")):
            with self.assertRaises(RevisionConflict):
                self.index.put(collection, key, "replacement", expected_revision=revision)
            with self.assertRaises(RevisionConflict):
                self.index.remove(collection, key, expected_revision=revision)
        self.index.put("tools", "guide", "manual")
        with self.assertRaises(RevisionConflict):
            self.index.remove("tools", "guide", expected_revision=revision)
        self.assertEqual(len(self.index.search("tools", "manual", eligible_ids={"guide"})), 1)

    def test_invalid_expected_revisions_cannot_become_unconditional(self):
        self.index.put("tools", "guide", "manual")
        for value in (True, False, 0, -1, 1.0, "1", 2**63):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.index.remove("tools", "guide", expected_revision=value)
            with self.assertRaises(ValueError):
                self.index.put("tools", "guide", "changed", expected_revision=value)
        self.assertEqual(self.index.search("tools", "manual")[0].text, "manual")
        self.index.remove("tools", "guide")
        self.index.remove("tools", "guide")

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
