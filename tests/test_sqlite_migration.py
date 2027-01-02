import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

from rmd import SQLiteIndex


_HORIZONTAL = pack("<2d", 1, 0)
_VERTICAL = pack("<2d", 0, 1)


class SQLiteMigrationTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "index.db"
        self.db = self.enterContext(closing(sqlite3.connect(self.path)))

    def seed(self, draft=False):
        columns = "vector BLOB" if draft else "vector TEXT, unit BLOB, unit_version INTEGER"
        self.db.executescript(f"""
            CREATE TABLE rmd_spaces (space TEXT PRIMARY KEY, dimensions INTEGER NOT NULL);
            INSERT INTO rmd_spaces VALUES ('demo', 2);
            CREATE TABLE rmd_passages (
                revision INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT NOT NULL,
                source_id TEXT NOT NULL, text TEXT NOT NULL, timestamp REAL NOT NULL,
                status TEXT NOT NULL, space TEXT, {columns},
                embedding_version INTEGER NOT NULL DEFAULT 0,
                UNIQUE (collection, source_id)
            );
        """)
        with self.db:
            if draft:
                self.db.execute("PRAGMA user_version = 1")
                self.db.execute(
                    "INSERT INTO rmd_passages VALUES (5, 'tools', 'a', 'guide', 0, 'active', 'demo', ?, 4)",
                    (_VERTICAL,),
                )
                return
            self.db.executemany(
                "INSERT INTO rmd_passages VALUES (?, 'tools', ?, 'guide', 0, ?, 'demo', ?, ?, ?, 4)",
                [(5, "a", "active", "[2, 0]", _HORIZONTAL, 4),
                 (9, "b", "inactive", "[0, 3]", _HORIZONTAL, 3)],
            )

    def rows(self):
        return self.db.execute(
            "SELECT revision, status, embedding_version, vector, unit, unit_version "
            "FROM rmd_passages ORDER BY revision"
        ).fetchall()

    def assert_migrated(self):
        with SQLiteIndex(self.path):
            self.assertEqual(self.rows(), [
                (5, "active", 4, _HORIZONTAL, None, None),
                (9, "inactive", 4, _VERTICAL, None, None),
            ])
            self.assertEqual(self.db.execute("PRAGMA user_version").fetchone(), (3,))

    def test_clears_duplicate_and_stale_caches_once(self):
        self.seed()
        self.assert_migrated()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            with SQLiteIndex(self.path) as reopened:
                self.assertEqual(reopened.search("tools", "guide")[0].revision, 5)

    def test_mixed_draft_keeps_blob_and_converts_json(self):
        self.seed()
        with self.db:
            self.db.execute("PRAGMA user_version = 1")
            self.db.execute("UPDATE rmd_passages SET vector = ? WHERE revision = 5", (_HORIZONTAL,))
        self.assert_migrated()

    def test_blob_only_draft_without_cache_columns(self):
        self.seed(draft=True)
        with SQLiteIndex(self.path):
            self.assertEqual(self.db.execute("PRAGMA user_version").fetchone(), (3,))
            self.assertEqual(self.db.execute("SELECT vector FROM rmd_passages").fetchall(), [(_VERTICAL,)])

    def test_migrates_v2_database_to_v3_with_fts5(self):
        self.db.executescript("""
            CREATE TABLE rmd_spaces (space TEXT PRIMARY KEY, dimensions INTEGER NOT NULL);
            INSERT INTO rmd_spaces VALUES ('demo', 2);
            CREATE TABLE rmd_passages (
                revision INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT NOT NULL,
                source_id TEXT NOT NULL, text TEXT NOT NULL, timestamp REAL NOT NULL,
                status TEXT NOT NULL, space TEXT, vector BLOB,
                embedding_version INTEGER NOT NULL DEFAULT 0, UNIQUE (collection, source_id)
            );
            CREATE INDEX rmd_active_revisions ON rmd_passages (collection, status, revision);
            PRAGMA user_version = 2;
        """)
        with self.db:
            self.db.execute(
                "INSERT INTO rmd_passages VALUES (5, 'tools', 'a', 'Straße BN-42', 0, 'active', 'demo', ?, 1)",
                (_HORIZONTAL,),
            )
        with SQLiteIndex(self.path) as index:
            self.assertEqual(self.db.execute("PRAGMA user_version").fetchone(), (3,))
            self.assertEqual([h.source_id for h in index.search("tools", "strasse")], ["a"])
            self.assertEqual([h.source_id for h in index.search("tools", "BN-42")], ["a"])
            index.put("tools", "b", "new lamp")
            self.assertEqual([h.source_id for h in index.search("tools", "lamp")], ["b"])
            index.remove("tools", "b")
            self.assertEqual(index.search("tools", "lamp"), [])

    def test_invalid_json_rolls_back_vectors_and_cache_cleanup(self):
        self.seed()
        with self.db:
            self.db.execute("UPDATE rmd_passages SET vector = '[' WHERE revision = 9")
        before = self.rows()
        with self.assertRaises(ValueError):
            SQLiteIndex(self.path)
        self.assertEqual(self.rows(), before)
        self.assertEqual(self.db.execute("PRAGMA user_version").fetchone(), (0,))

    def test_wrong_dimension_in_later_batch_rolls_back_and_allows_retry(self):
        self.seed()
        with self.db:
            self.db.executemany(
                "INSERT INTO rmd_passages (collection, source_id, text, timestamp, status, space, vector) "
                "VALUES ('tools', ?, 'manual', 0, 'active', 'demo', ?)",
                [(str(i), "[1, 0]") for i in range(130)] + [("last", "[1]")],
            )
        before = self.rows()
        with self.assertRaisesRegex(ValueError, "dimensions"):
            SQLiteIndex(self.path)
        self.assertEqual(self.rows(), before)
        with self.db:
            self.db.execute("UPDATE rmd_passages SET vector = '[1, 0]' WHERE source_id = 'last'")
        with SQLiteIndex(self.path):
            self.assertEqual([r[3] for r in self.rows()], [_HORIZONTAL, _VERTICAL] + [_HORIZONTAL] * 131)

    def test_old_writer_cannot_restore_json(self):
        self.seed()
        with SQLiteIndex(self.path):
            before = self.rows()
            for sql in (
                "INSERT INTO rmd_passages (collection, source_id, text, timestamp, status, space, vector) "
                "VALUES ('tools', 'new', 'guide', 0, 'active', 'demo', '[1, 0]')",
                "INSERT OR REPLACE INTO rmd_passages "
                "(collection, source_id, text, timestamp, status, space, vector, unit, unit_version) "
                "VALUES ('tools', 'a', 'replacement', 0, 'active', 'demo', '[1, 0]', zeroblob(16), 0)",
                "UPDATE rmd_passages SET vector = '[1, 0]' WHERE revision = 5",
            ):
                with self.subTest(sql=sql), self.db, self.assertRaises(sqlite3.IntegrityError):
                    self.db.execute(sql)
            self.assertEqual(self.rows(), before)

    def test_old_writer_can_insert_and_clear_without_vectors(self):
        self.seed()
        with SQLiteIndex(self.path):
            with self.db:
                self.db.execute(
                    "INSERT INTO rmd_passages (collection, source_id, text, timestamp, status) "
                    "VALUES ('tools', 'plain', 'guide', 0, 'active')"
                )
                self.db.execute("UPDATE rmd_passages SET space = NULL, vector = NULL WHERE revision = 5")
            self.assertEqual(self.db.execute(
                "SELECT source_id FROM rmd_passages WHERE vector IS NULL ORDER BY source_id"
            ).fetchall(), [("a",), ("plain",)])
