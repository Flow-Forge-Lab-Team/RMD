import sqlite3
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rmd import Embedding, Hit, RevisionConflict, SQLiteIndex, rank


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
        angled = Embedding("demo", (3, 4))
        for collection, key, status, vec in [
            ("tools", "a", "active", angled),
            ("tools", "d", "active", self.vector),
            ("Tools", "a", "active", self.vector),
            ("tools", "b", "inactive", self.vector),
            ("tools", "c", "active", self.vector),
        ]:
            self.index.put(collection, key, f"saw {key}", embedding=vec, status=status)
        seen = []

        def capture(query, rows, **kwargs):
            seen.extend(rows)
            return rank(query, seen, **kwargs)

        with patch("rmd.sqlite_index.rank", capture):
            hits = self.index.search(
                "tools", "saw", eligible_ids=iter(["a", "b", "d"]), query_embedding=self.vector
            )
        self.assertEqual([item.source_id[0] for item in seen], ["a", "d"])
        self.assertAlmostEqual(seen[0].similarity, 0.6)
        self.assertEqual(seen[1].similarity, 1.0)
        self.assertEqual([(h.collection, h.source_id) for h in hits], [("tools", "d"), ("tools", "a")])
        self.index.remove("tools", "a")
        self.assertEqual(self.index.search("Tools", "saw")[0].source_id, "a")

    def test_small_selection_only_decodes_eligible_rows(self):
        for i in range(40):
            self.index.put("tools", f"outside-{i}", f"excluded {i}", embedding=self.vector)
        self.index.put("tools", "a", "saw")
        decoded = []

        def decode(value):
            decoded.append(value)
            return value.decode()

        self.index._db.text_factory = decode
        hits = self.index.search("tools", "saw", eligible_ids=["a"], query_embedding=self.vector)
        self.assertEqual([h.source_id for h in hits], ["a"])
        self.assertEqual(decoded, [b"a", b"saw"])

    def test_legacy_json_database_migrates_in_place(self):
        legacy_path = self.path.with_name("legacy.db")
        db = sqlite3.connect(legacy_path)
        with db:
            db.executescript("""
                CREATE TABLE rmd_spaces (space TEXT PRIMARY KEY, dimensions INTEGER NOT NULL);
                CREATE TABLE rmd_passages (
                    revision INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT NOT NULL,
                    source_id TEXT NOT NULL, text TEXT NOT NULL, timestamp REAL NOT NULL,
                    status TEXT NOT NULL, space TEXT, vector TEXT,
                    embedding_version INTEGER NOT NULL DEFAULT 0, UNIQUE (collection, source_id)
                );
                INSERT INTO rmd_spaces VALUES ('demo', 2);
                INSERT INTO rmd_passages VALUES (1, 'tools', 'legacy', 'bike guide', 0, 'active', 'demo', '[1, 0]', 2);
                INSERT INTO rmd_passages VALUES (2, 'tools', 'angled', 'lamp guide', 0, 'active', 'demo', '[3, 4]', 0);
                INSERT INTO rmd_passages VALUES (3, 'tools', 'old', 'old guide', 0, 'archived', 'demo', '[0, 1]', 1);
            """)
        db.close()
        with SQLiteIndex(legacy_path) as index:
            self.assertEqual(index._db.execute("PRAGMA user_version").fetchone()[0], 3)
            types = index._db.execute(
                "SELECT revision, typeof(vector), embedding_version FROM rmd_passages ORDER BY revision"
            ).fetchall()
            self.assertEqual(types, [(1, "blob", 2), (2, "blob", 0), (3, "blob", 1)])
            hits = index.search("tools", "unrelated", query_embedding=self.vector)
            self.assertEqual([(h.source_id, h.revision) for h in hits], [("legacy", 1), ("angled", 2)])
            with self.assertRaises(ValueError):
                index.search("tools", "", query_embedding=Embedding("demo", (1,)))
        with SQLiteIndex(legacy_path) as reopened:
            hits = reopened.search("tools", "unrelated", query_embedding=Embedding("demo", (3, 4)), min_similarity=1)
            self.assertEqual([h.source_id for h in hits], ["angled"])

    def test_newer_format_is_left_untouched(self):
        path = self.path.with_name("future.db")
        db = sqlite3.connect(path)
        self.addCleanup(db.close)
        db.execute("PRAGMA user_version = 4")
        with self.assertRaisesRegex(ValueError, "version"):
            SQLiteIndex(path)
        self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 4)
        self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [])

    def test_negative_zero_and_scaled_vectors_hit_unit_cutoff(self):
        self.index.put("tools", "a", "chair", embedding=Embedding("demo", (1.0, 1.0, -0.0)))
        self.index.put("tools", "b", "desk", embedding=Embedding("demo", (2.0, 2.0, 0.0)))
        self.index.put("tools", "c", "table", embedding=Embedding("demo", (1.0, -1.0, 0.0)))
        query = Embedding("demo", (1.0, 1.0, 0.0))
        hits = self.index.search("tools", "other", query_embedding=query, min_similarity=1)
        self.assertEqual([h.source_id for h in hits], ["a", "b"])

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

    def test_adapted_sqlite_ids_cannot_expand_eligibility(self):
        class Key(str):
            def __conform__(self, protocol):
                if protocol is sqlite3.PrepareProtocol:
                    return self.lower()

        self.index.put("tools", "a", "saw", embedding=self.vector)
        for ids in ([Key("A")], [Key("A"), *map(str, range(513))]):
            with self.subTest(size=len(ids)):
                hits = self.index.search("tools", "saw", eligible_ids=ids, query_embedding=self.vector)
                self.assertEqual(hits, [])

        self.index.put("tools", "A", "saw", embedding=self.vector)
        self.index._db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 6)
        for size in (1, 4, 5, 6):
            ids = [Key("A"), *map(str, range(size - 1))]
            for vector in (None, self.vector):
                with self.subTest(size=size, vector=vector):
                    hits = self.index.search("tools", "saw", eligible_ids=ids, query_embedding=vector)
                    self.assertEqual([hit.source_id for hit in hits], ["A"])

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

    def test_put_many_atomic_and_timestamp_validation(self):
        revs = self.index.put_many("tools", [
            ("a", "saw", 1, "active", self.vector),
            ("b", "hammer", 10**20, "active", self.vector),
        ])
        self.assertEqual(len(revs), 2)
        self.assertGreater(revs[1], revs[0])
        self.assertEqual(len(self.index.search("tools", "", query_embedding=self.vector)), 2)
        self.assertEqual(self.index.put_many("tools", []), [])
        for bad_ts in (True, False, float("inf"), float("nan"), 10**400):
            with self.subTest(bad_ts=bad_ts), self.assertRaises(ValueError):
                self.index.put("tools", "bad", "text", timestamp=bad_ts)
        with self.assertRaises(UnicodeEncodeError):
            self.index.put("tools", "a", "\ud800")
        self.assertEqual([h.source_id for h in self.index.search("tools", "saw")], ["a"])
        with self.assertRaises(UnicodeEncodeError):
            self.index.put_many("tools", [
                ("c", "drill", 0, "active", Embedding("fresh", (1,))),
                ("a", "\ud800"),
            ])
        self.assertEqual([h.source_id for h in self.index.search("tools", "saw")], ["a"])
        self.assertEqual(self.index.search("tools", "drill"), [])
        self.index.put("tools", "c", "drill", embedding=Embedding("fresh", (1, 0)))

    def test_busy_commit_rolls_back_without_wedging(self):
        self.index.put("tools", "a", "saw")
        blocker = sqlite3.connect(self.path)
        self.addCleanup(blocker.close)
        blocker.execute("BEGIN")
        blocker.execute("SELECT 1 FROM rmd_passages").fetchall()
        self.index._db.execute("PRAGMA busy_timeout = 1")
        with self.assertRaises(sqlite3.OperationalError):
            self.index.put("tools", "a", "hammer")
        blocker.rollback()
        self.assertFalse(self.index._db.in_transaction)
        self.index.put("tools", "b", "drill")
        self.assertEqual([h.source_id for h in self.index.search("tools", "saw")], ["a"])
        self.assertEqual([h.source_id for h in self.index.search("tools", "drill")], ["b"])

    def test_reentrant_string_adapter_cannot_observe_uncommitted_writes(self):
        leaked = []

        class Trap(str):
            def __conform__(self, protocol):
                if protocol is sqlite3.PrepareProtocol:
                    leaked.append("called")
                    raise AssertionError("adapter must not execute")

        self.index.put_many("tools", [("a", "alpha"), ("b", Trap("beta"))])
        self.assertEqual(leaked, [])
        self.assertEqual([h.source_id for h in self.index.search("tools", "beta")], ["b"])

    def test_put_many_streams_generators_rolls_back_and_skips_unit_cache(self):
        vec = Embedding("stream-space", (3.0, 4.0))
        cached = Embedding("stream-space", (1.0, 0.0))
        cached._unit()
        self.assertIsNone(vec._unit_cache)
        self.assertIsNotNone(cached._unit_cache)

        revs = self.index.put_many(
            "tools",
            (row for row in [("a", "alpha", 1, "active", vec), ("b", "beta", 2, "active", cached)]),
        )
        self.assertEqual(len(revs), 2)
        self.assertIsNone(vec._unit_cache)
        self.assertEqual([h.source_id for h in self.index.search("tools", "", query_embedding=vec)], ["a", "b"])

        def failing_stream():
            yield ("c", "gamma", 3, "active", Embedding("rollback-space", (1.0,)))
            raise ValueError("stream aborted")

        with self.assertRaisesRegex(ValueError, "stream aborted"):
            self.index.put_many("tools", failing_stream())
        self.assertEqual(self.index.search("tools", "gamma"), [])
        self.index.put("tools", "c", "gamma", embedding=Embedding("rollback-space", (1.0, 2.0)))

        for action in (
            lambda: self.index.search("tools", "alpha"),
            lambda: self.index.put("tools", "nested", "nested"),
            lambda: self.index.close(),
        ):
            def reentrant(fn=action):
                yield ("d", "delta")
                fn()
                yield ("e", "epsilon")

            with self.assertRaisesRegex(RuntimeError, "already in progress"):
                self.index.put_many("tools", reentrant())
            self.assertEqual(self.index.search("tools", "delta"), [])
            self.assertEqual(self.index.search("tools", "nested"), [])
        self.assertEqual([h.source_id for h in self.index.search("tools", "alpha")], ["a"])

    def test_utf16_database_is_rejected(self):
        utf16_path = self.path.with_name("utf16.db")
        db = sqlite3.connect(utf16_path)
        db.execute("PRAGMA encoding = 'UTF-16le'")
        db.execute("CREATE TABLE t (x INTEGER)")
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            SQLiteIndex(utf16_path)

    def test_fts5_multilingual_matches_scan_and_isolates_collections(self):
        cases = [
            ("ko", "서울역 창고 열쇠", "창고"),
            ("ja", "ガス 点検 メーター", "ガス"),
            ("ru", "новый ёж и йога", "новый"),
            ("el", "άνοιξη στην Αθήνα", "άνοιξη"),
            ("he", "שָׁלוֹם עוֹלָם", "שלום"),
            ("ar", "اللغة العَرَبِيَّة", "العربية"),
            ("uk", "їжак у саду", "їжак"),
            ("hi", "नमस्ते दुनिया", "नमस्ते"),
            ("ntl", "ᦰ marker", "ᦰ"),
            ("de", "Straße guide", "strasse"),
            ("fr", "Café_MX-13/A.2", "cafe"),
            ("code", "Station QX-17/B.4 log", "QX-17/B.4"),
            ("hyphen", "local-first journal", "local-first"),
        ]
        rows = [(f"id-{i}", f"item {i} BN-{i}", 0, "active", self.vector) for i in range(600)]
        for sid, text, _ in cases:
            rows.append((sid, text))
        self.index.put_many("tools", rows)
        self.index.put_many("other", [("o1", "item 550 BN-550"), ("o2", "Straße guide")])
        self.assertEqual([h.source_id for h in self.index.search("tools", "MX-13/A.2")], ["fr"])
        for sid, _, query in cases:
            with self.subTest(sid=sid, query=query):
                fts_hits = self.index.search("tools", query)
                wide_scope = [sid] + [f"id-{i}" for i in range(550)]
                fts_scoped = self.index.search("tools", query, eligible_ids=wide_scope)
                mid_scope = [sid] + [f"id-{i}" for i in range(35)]
                scan_mid = self.index.search("tools", query, eligible_ids=mid_scope)
                scan_one = self.index.search("tools", query, eligible_ids=[sid])
                self.assertEqual([h.source_id for h in fts_hits], [sid])
                self.assertEqual(fts_scoped, fts_hits)
                self.assertEqual(scan_mid, fts_hits)
                self.assertEqual(scan_one, fts_hits)
        self.assertEqual([h.source_id for h in self.index.search("tools", "BN-550")], ["id-550"])
        self.assertEqual([h.source_id for h in self.index.search("other", "BN-550")], ["o1"])
        self.assertEqual(self.index.search("tools", "BN-999"), [])
        scope = [f"id-{i}" for i in range(550)]
        hits = self.index.search("tools", "", query_embedding=self.vector, eligible_ids=scope)
        self.assertEqual([h.source_id for h in hits], [f"id-{i}" for i in range(5)])
