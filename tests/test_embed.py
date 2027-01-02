import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from rmd import Embedding, SQLiteIndex


class EmbedTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        path = Path(folder) / "index.db"
        self.index = self.enterContext(SQLiteIndex(path))
        self.other = self.enterContext(SQLiteIndex(path))
        self.vector = Embedding("demo", (1, 0))
        self.a = self.index.put("tools", "a", "saw")
        self.b = self.index.put("tools", "b", "hammer")
        self.selected = {"a": self.a, "b": self.b}

    def embed(self, callback, **kwargs):
        return self.index.embed("tools", eligible=self.selected, space="demo",
                                callback=callback, **kwargs)

    def fake(self, texts):
        return dict.fromkeys(texts, self.vector)

    def semantic(self):
        return [hit.source_id for hit in self.other.search("tools", "", query_embedding=self.vector)]

    def test_scope_and_incremental_batches(self):
        self.index.put("tools", "hidden", "unselected")
        self.selected["draft"] = self.index.put("tools", "draft", "draft", status="draft")
        self.selected["other"] = self.index.put("Tools", "other", "other")
        self.selected["old"] = self.index.put("tools", "old", "old")
        self.index.put("tools", "old", "replacement")
        self.selected["wrong"] = self.index.put("tools", "different", "different")
        self.selected["same"] = self.index.put("tools", "same", "same", embedding=self.vector)
        callback = Mock(side_effect=self.fake)
        self.assertEqual(self.embed(callback, batch_size=1), 2)
        self.assertEqual([c.args[0] for c in callback.call_args_list],
                         [{self.a: "saw"}, {self.b: "hammer"}])
        self.assertEqual(self.embed(callback), 0)
        self.index.put("tools", "a", "new")
        self.assertEqual(self.embed(callback), 0)
        self.assertEqual(callback.call_count, 2)
        new = self.index.search("tools", "new")[0]
        self.selected["a"] = new.revision
        self.assertEqual(self.embed(callback), 1)
        callback.assert_called_with({new.revision: "new"})
        self.assertTrue(self.other.is_current(new))

    def test_refusal_outage_and_caller_retry(self):
        callback = Mock(side_effect=[{self.a: self.vector}, PermissionError(), ConnectionError()])
        with self.assertRaises(PermissionError):
            self.embed(callback, batch_size=1)
        self.assertEqual(self.semantic(), ["a"])
        with self.assertRaises(ConnectionError):
            self.embed(callback)
        self.assertEqual(callback.call_count, 3)
        self.assertEqual(self.other.search("tools", "hammer")[0].source_id, "b")
        callback = Mock(side_effect=self.fake)
        self.assertEqual(self.embed(callback), 1)
        callback.assert_called_once_with({self.b: "hammer"})
        self.assertEqual(self.semantic(), ["a", "b"])

    def test_invalid_batches_leave_no_changes(self):
        v = self.vector
        for response in [
            None, [v, v], {}, {self.a: v}, {self.a: v, 999: v},
            {self.a: v, self.b: v, 999: v}, {float(self.a): v, self.b: v},
            {self.a: v, self.b: None}, {self.a: v, self.b: Embedding("other", (1, 0))},
            {self.a: v, self.b: Embedding("demo", (1,))},
        ]:
            with self.assertRaises(ValueError):
                self.embed(lambda texts: response)
            self.assertEqual(self.semantic(), [])
        self.other.put("other", "c", "third", embedding=Embedding("demo", (1,)))
        with self.assertRaises(ValueError):
            self.embed(self.fake)
        self.assertEqual(self.semantic(), [])

    def test_invalid_selection_and_limits(self):
        callback = Mock()
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                self.embed(callback, batch_size=size)
        for invalid in (None, "a", ["a"], {"a": True}, {"a": self.a, " ": self.b}):
            self.selected = invalid
            with self.assertRaises((TypeError, ValueError)):
                self.embed(callback, batch_size=1)
        self.selected = {}
        self.assertEqual(self.embed(callback), 0)
        callback.assert_not_called()

    def test_replacement_between_batches_is_never_sent(self):
        def replace(texts):
            self.other.put("tools", "b", "unapproved")
            return self.fake(texts)

        callback = Mock(side_effect=replace)
        self.assertEqual(self.embed(callback, batch_size=1), 1)
        callback.assert_called_once_with({self.a: "saw"})

    def test_concurrent_changes_and_deletion(self):
        self.selected["c"] = self.index.put("tools", "c", "drill")
        self.selected["d"] = self.index.put("tools", "d", "wrench")

        def change(texts):
            self.other.put("tools", "a", "replacement")
            self.other.remove("tools", "b")
            self.other.remove("tools", "c")
            self.other.put("tools", "c", "drill")
            return self.fake(texts)

        self.assertEqual(self.embed(change), 1)
        self.assertEqual(self.semantic(), ["d"])

    def test_stale_batch_checks_dimensions_without_registering_a_new_space(self):
        self.other.put("tools", "existing", "drill", embedding=self.vector)

        def remove(texts):
            self.other.remove("tools", "a")
            self.other.remove("tools", "b")
            return dict.fromkeys(texts, Embedding("demo", (1,)))

        with self.assertRaises(ValueError):
            self.embed(remove)
        revision = self.index.put("tools", "a", "saw")

        def discard(texts):
            self.other.remove("tools", "a")
            return {revision: Embedding("fresh", (1,))}

        written = self.index.embed("tools", eligible={"a": revision}, space="fresh", callback=discard)
        self.assertEqual(written, 0)
        self.index.put("tools", "b", "hammer", embedding=Embedding("fresh", (1, 0)))

    def test_competing_embedding_wins(self):
        winner = Embedding("other", (1,))

        def compete(texts):
            self.other.embed("tools", eligible=self.selected, space="other",
                             callback=lambda batch: dict.fromkeys(batch, winner))
            return self.fake(texts)

        self.assertEqual(self.embed(compete), 0)
        self.assertEqual(self.semantic(), [])
        self.assertEqual(len(self.index.search("tools", "", query_embedding=winner)), 2)
        self.assertEqual(self.embed(self.fake), 2)
        self.assertEqual(self.semantic(), ["a", "b"])

    def test_competing_write_restoring_original_vector(self):
        self.embed(self.fake)

        def compete(texts):
            self.other.embed("tools", eligible=self.selected, space="temporary",
                             callback=lambda batch: dict.fromkeys(batch, Embedding("temporary", (1,))))
            self.other.embed("tools", eligible=self.selected, space="demo", callback=self.fake)
            return dict.fromkeys(texts, Embedding("next", (1,)))

        written = self.index.embed("tools", eligible=self.selected, space="next", callback=compete)
        self.assertEqual(written, 0)
        self.assertEqual(self.semantic(), ["a", "b"])

    def test_upgrade_existing_database(self):
        folder = self.enterContext(TemporaryDirectory())
        path = Path(folder) / "old.db"
        db = sqlite3.connect(path)
        with db:
            db.execute("""CREATE TABLE rmd_passages (
                revision INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT NOT NULL,
                source_id TEXT NOT NULL, text TEXT NOT NULL, timestamp REAL NOT NULL,
                status TEXT NOT NULL, space TEXT, vector TEXT, UNIQUE (collection, source_id)
            )""")
            db.execute("INSERT INTO rmd_passages VALUES (1, 'tools', 'a', 'saw', 0, 'active', NULL, NULL)")
        db.close()
        with SQLiteIndex(path) as index:
            written = index.embed("tools", eligible={"a": 1}, space="demo", callback=self.fake)
            self.assertEqual(written, 1)
            self.assertEqual(index.search("tools", "", query_embedding=self.vector)[0].revision, 1)

    def test_fills_batches_across_already_embedded_rows(self):
        c = self.index.put("tools", "c", "drill", embedding=self.vector)
        d = self.index.put("tools", "d", "wrench", embedding=self.vector)
        e = self.index.put("tools", "e", "plier")
        eligible = {"c": c, "a": self.a, "d": d, "b": self.b, "e": e}
        callback = Mock(side_effect=self.fake)
        written = self.index.embed("tools", eligible=eligible, space="demo", callback=callback, batch_size=2)
        self.assertEqual(written, 3)
        self.assertEqual([set(call.args[0]) for call in callback.call_args_list], [{self.a, self.b}, {e}])
