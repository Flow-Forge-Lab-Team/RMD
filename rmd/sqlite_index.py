from array import array
from contextlib import contextmanager
import json
import math
import re
import sqlite3
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .matching import Embedding, _DOT, _EPS, _check_min_similarity, _scaled_unit
from .ranking import Candidate, _SEP, _check_filters, _parse_query, _words, rank

_BIG = sys.byteorder == "big"
_JSON_EACH_LIMIT = 16384
_SMALL_SCOPE_LIMIT = 2048
_FTS_UNSAFE = re.compile(r"[\u19b0-\u19c0\u19c8\u19c9\u1cf2\u1cf3]")
_TABLES = """
CREATE TABLE IF NOT EXISTS rmd_spaces (space TEXT PRIMARY KEY, dimensions INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rmd_passages (
    revision INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT NOT NULL, source_id TEXT NOT NULL,
    text TEXT NOT NULL, timestamp REAL NOT NULL, status TEXT NOT NULL, space TEXT, vector BLOB,
    embedding_version INTEGER NOT NULL DEFAULT 0, UNIQUE (collection, source_id)
);
"""
_FTS_STATEMENTS = (
    "DROP INDEX IF EXISTS rmd_active_revisions",
    "CREATE INDEX IF NOT EXISTS rmd_active_revisions ON rmd_passages (collection) WHERE status = 'active'",
    "CREATE VIRTUAL TABLE IF NOT EXISTS rmd_fts USING fts5("
    "col, terms, tokenize=\"unicode61 remove_diacritics 0 separators '_'\")",
    "CREATE TRIGGER IF NOT EXISTS rmd_fts_insert AFTER INSERT ON rmd_passages "
    "BEGIN INSERT INTO rmd_fts(rowid, col, terms) "
    "VALUES (NEW.revision, 'c' || lower(hex(CAST(NEW.collection AS BLOB))), NEW.text); END",
    "CREATE TRIGGER IF NOT EXISTS rmd_fts_delete AFTER DELETE ON rmd_passages "
    "BEGIN DELETE FROM rmd_fts WHERE rowid = OLD.revision; END",
    "CREATE TRIGGER IF NOT EXISTS rmd_fts_update AFTER UPDATE OF collection, text ON rmd_passages "
    "BEGIN UPDATE rmd_fts SET col = 'c' || lower(hex(CAST(NEW.collection AS BLOB))), terms = NEW.text "
    "WHERE rowid = NEW.revision; END",
)


class RevisionConflict(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Hit:
    collection: str
    source_id: str
    revision: int
    text: str = field(repr=False)
    timestamp: float


def _key(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Collection and source ID must be nonempty strings")
    plain = str.__str__(value)
    if not plain.strip():
        raise ValueError("Collection and source ID must be nonempty strings")
    return plain


def _text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Text and status must be strings")
    return str.__str__(value)


def _revision(value: int) -> int:
    if type(value) is not int or not 0 < value < 2**63:
        raise ValueError("Invalid revision")
    return value


def _timestamp(value: float) -> float:
    if type(value) not in (int, float):
        raise ValueError("Timestamp must be finite")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError("Timestamp must be finite") from None
    if not math.isfinite(result):
        raise ValueError("Timestamp must be finite")
    return result


def _doubles(data) -> array:
    buf = array("d", data)
    if _BIG:
        buf.byteswap()
    return buf


def _vector_blob(embedding: Embedding) -> bytes:
    unit = embedding._unit_cache
    return _doubles(_scaled_unit(embedding.values) if unit is None else unit).tobytes()


def _col_token(collection: str) -> str:
    return "c" + collection.encode("utf-8").hex()


def _fts_terms(text: str) -> str:
    segs: set[str] = set()
    for word in _words(text):
        if "-" in word or "." in word or "/" in word:
            segs.update(_SEP.split(word))
        else:
            segs.add(word)
    return " ".join(sorted(segs))


def _sync_fts(db: sqlite3.Connection, revision: int, text: str) -> None:
    if not text.isascii():
        db.execute("UPDATE rmd_fts SET terms = ? WHERE rowid = ?", (_fts_terms(text), revision))


def _fts_query(
    collection: str, simple: set[str], code_compounds: tuple[tuple[str, tuple[str, ...]], ...]
) -> str:
    clauses = [f'"{term}"' for term in simple if "-" not in term and "." not in term and "/" not in term]
    clauses.extend("(" + " AND ".join(f'"{part}"' for part in parts) + ")" for _, parts in code_compounds)
    return f"col:{_col_token(collection)} AND (" + " OR ".join(clauses) + ")"


def _check_encoding(db: sqlite3.Connection) -> None:
    if db.execute("PRAGMA encoding").fetchone()[0] != "UTF-8":
        raise ValueError("RMD requires a UTF-8 SQLite database")


def _version(db: sqlite3.Connection) -> int:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, 1, 2, 3):
        raise ValueError("Unsupported SQLite index version")
    return version


def _upgrade(db: sqlite3.Connection) -> None:
    try:
        db.executescript("BEGIN IMMEDIATE;" + _TABLES)
        version = _version(db)
        if version == 3:
            db.commit()
            return
        if version < 2:
            columns = {row[1] for row in db.execute("PRAGMA table_info(rmd_passages)")}
            if "embedding_version" not in columns:
                db.execute("ALTER TABLE rmd_passages ADD COLUMN embedding_version INTEGER NOT NULL DEFAULT 0")
            clear = "".join(f", {col} = NULL" for col in ("unit", "unit_version") if col in columns)
            last = 0
            while rows := db.execute(
                "SELECT revision, space, vector, dimensions FROM rmd_passages LEFT JOIN rmd_spaces USING (space) "
                "WHERE revision > ? ORDER BY revision LIMIT 64",
                (last,),
            ).fetchall():
                for revision, space, vector, dimensions in rows:
                    convert = isinstance(vector, str)
                    if convert:
                        values = json.loads(vector)
                        if not isinstance(values, list):
                            raise ValueError("Expected a JSON vector")
                        vector = _vector_blob(Embedding(space, tuple(values)))
                    if vector is not None and (
                        not isinstance(vector, bytes) or not dimensions or len(vector) != 8 * dimensions
                    ):
                        raise ValueError("Embedding dimensions must match")
                    if clear or convert:
                        db.execute(f"UPDATE rmd_passages SET vector = ?{clear} WHERE revision = ?", (vector, revision))
                last = rows[-1][0]
            for event in ("INSERT", "UPDATE"):
                db.execute(
                    f"CREATE TRIGGER IF NOT EXISTS rmd_binary_{event} BEFORE {event} ON rmd_passages "
                    "WHEN typeof(NEW.vector) NOT IN ('null', 'blob') "
                    "BEGIN SELECT RAISE(ABORT, 'RMD requires binary vectors. Upgrade the writer.'); END"
                )
        for statement in _FTS_STATEMENTS:
            db.execute(statement)
        db.execute("DELETE FROM rmd_fts")
        last = 0
        while rows := db.execute(
            "SELECT revision, collection, text FROM rmd_passages WHERE revision > ? ORDER BY revision LIMIT 64",
            (last,),
        ).fetchall():
            db.executemany(
                "INSERT INTO rmd_fts(rowid, col, terms) VALUES (?, ?, ?)",
                [(rev, _col_token(col), text if text.isascii() else _fts_terms(text)) for rev, col, text in rows],
            )
            last = rows[-1][0]
        db.execute("PRAGMA user_version = 3")
        db.commit()
    except BaseException:
        if db.in_transaction:
            db.rollback()
        raise


class SQLiteIndex:
    def __init__(self, path: str | Path, *, search_binary: str | Path | None = None):
        self._native = None
        self._spaces: dict[str, int] = {}
        self._writing = False
        self._db = sqlite3.connect(path)
        try:
            _check_encoding(self._db)
            if _version(self._db) < 3:
                _upgrade(self._db)
            if search_binary is not None:
                from ._native import NativeSearch

                database = self._db.execute("PRAGMA database_list").fetchone()[2]
                if database:
                    self._native = NativeSearch(search_binary, database)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._check_not_writing()
        self._db.close()
        if self._native is not None:
            self._native.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _check_not_writing(self) -> None:
        if self._writing:
            raise RuntimeError("Index write already in progress")

    @contextmanager
    def _atomic_write(self):
        self._check_not_writing()
        pending: dict[str, int] = {}
        self._writing = True
        try:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield pending
                self._db.commit()
            except BaseException:
                if self._db.in_transaction:
                    self._db.rollback()
                raise
            self._spaces.update(pending)
        finally:
            self._writing = False

    def _require_revision(self, key: tuple[str, str], revision: int) -> None:
        _revision(revision)
        if not self._db.execute(
            "SELECT 1 FROM rmd_passages WHERE collection = ? AND source_id = ? AND revision = ?",
            (*key, revision),
        ).fetchone():
            raise RevisionConflict("Passage is missing or has changed")

    def _check_space(
        self, space: str, dimensions: int, *, register: bool, pending: dict[str, int]
    ) -> None:
        known = self._spaces.get(space, pending.get(space))
        if known is not None:
            if known != dimensions:
                raise ValueError("Embedding dimensions must match")
            return
        if register:
            self._db.execute("INSERT OR IGNORE INTO rmd_spaces VALUES (?, ?)", (space, dimensions))
        stored = self._db.execute("SELECT dimensions FROM rmd_spaces WHERE space = ?", (space,)).fetchone()
        if stored is not None:
            if stored[0] != dimensions:
                raise ValueError("Embedding dimensions must match")
            pending[space] = stored[0]

    def _write_row(
        self, key: tuple[str, str], text: str, timestamp: float, status: str,
        embedding: Embedding | None, pending: dict[str, int],
    ) -> int:
        space = vector = None
        if embedding is not None:
            self._check_space(embedding.space, len(embedding.values), register=True, pending=pending)
            space, vector = embedding.space, _vector_blob(embedding)
        self._db.execute("DELETE FROM rmd_passages WHERE collection = ? AND source_id = ?", key)
        revision = self._db.execute(
            "INSERT INTO rmd_passages "
            "(collection, source_id, text, timestamp, status, space, vector) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (*key, text, timestamp, status, space, vector),
        ).lastrowid
        _sync_fts(self._db, revision, text)
        return revision

    def _validate_record(self, row: tuple) -> tuple[str, str, float, str, Embedding | None]:
        if not isinstance(row, tuple) or not 2 <= len(row) <= 5:
            raise ValueError(
                "Each record must be a 2-to-5 tuple of (source_id, text[, timestamp[, status[, embedding]]])"
            )
        sid = _key(row[0])
        text = _text(row[1])
        ts = _timestamp(row[2] if len(row) > 2 else 0)
        status = _text(row[3] if len(row) > 3 else "active")
        emb = row[4] if len(row) > 4 else None
        if emb is not None and not isinstance(emb, Embedding):
            raise ValueError("Expected an Embedding or None")
        return sid, text, ts, status, emb

    def put(
        self, collection: str, source_id: str, text: str, *, timestamp: float = 0,
        status: str = "active", embedding: Embedding | None = None, expected_revision: int | None = None,
    ) -> int:
        key = (_key(collection), _key(source_id))
        body, state = _text(text), _text(status)
        if embedding is not None and not isinstance(embedding, Embedding):
            raise ValueError("Expected an Embedding or None")
        ts = _timestamp(timestamp)
        if expected_revision is not None:
            _revision(expected_revision)
        with self._atomic_write() as pending:
            if expected_revision is not None:
                self._require_revision(key, expected_revision)
            return self._write_row(key, body, ts, state, embedding, pending)

    def put_many(self, collection: str, records: Iterable[tuple]) -> list[int]:
        self._check_not_writing()
        col = _key(collection)
        it = iter(records)
        try:
            first = self._validate_record(next(it))
        except StopIteration:
            return []
        revisions: list[int] = []
        with self._atomic_write() as pending:
            sid, text, ts, status, emb = first
            revisions.append(self._write_row((col, sid), text, ts, status, emb, pending))
            for row in it:
                sid, text, ts, status, emb = self._validate_record(row)
                revisions.append(self._write_row((col, sid), text, ts, status, emb, pending))
        return revisions

    def embed(
        self, collection: str, *, eligible: Mapping[str, int], space: str,
        callback: Callable[[dict[int, str]], Mapping[int, Embedding]], batch_size: int = 32,
    ) -> int:
        self._check_not_writing()
        collection = _key(collection)
        space = _key(space)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        if not isinstance(eligible, Mapping):
            raise TypeError("Pass a mapping of source IDs to revisions")
        selected = [(_key(sid), _revision(rev)) for sid, rev in eligible.items()]
        db, written = self._db, 0

        def flush(texts: dict[int, str], snapshots: dict[int, tuple[str, int]]) -> int:
            response = callback(texts)
            vectors = dict(response) if isinstance(response, Mapping) else None
            if (
                vectors is None or vectors.keys() != snapshots.keys()
                or any(type(k) is not int or not isinstance(v, Embedding) or v.space != space for k, v in vectors.items())
            ):
                raise ValueError("Expected embeddings for each batch revision in the requested space")
            dims = {len(v.values) for v in vectors.values()}
            if len(dims) != 1:
                raise ValueError("Embedding dimensions must match")
            dim = dims.pop()
            with self._atomic_write() as pending:
                self._check_space(space, dim, register=False, pending=pending)
                updated = 0
                for rev, (sid, ver) in snapshots.items():
                    updated += db.execute(
                        "UPDATE rmd_passages SET space = ?, vector = ?, embedding_version = embedding_version + 1 "
                        "WHERE collection = ? AND source_id = ? AND revision = ? AND status = 'active' AND embedding_version = ?",
                        (space, _vector_blob(vectors[rev]), collection, sid, rev, ver),
                    ).rowcount
                if updated:
                    self._check_space(space, dim, register=True, pending=pending)
            return updated

        texts: dict[int, str] = {}
        snapshots: dict[int, tuple[str, int]] = {}
        for sid, rev in selected:
            row = db.execute(
                "SELECT text, embedding_version FROM rmd_passages "
                "WHERE collection = ? AND source_id = ? AND revision = ? AND status = 'active' AND space IS NOT ?",
                (collection, sid, rev, space),
            ).fetchone()
            if row is not None:
                texts[rev], snapshots[rev] = row[0], (sid, row[1])
                if len(texts) == batch_size:
                    written += flush(texts, snapshots)
                    texts, snapshots = {}, {}
        if texts:
            written += flush(texts, snapshots)
        return written

    def remove(self, collection: str, source_id: str, *, expected_revision: int | None = None) -> None:
        key = (_key(collection), _key(source_id))
        if expected_revision is not None:
            _revision(expected_revision)
        with self._atomic_write():
            if expected_revision is not None:
                self._require_revision(key, expected_revision)
            self._db.execute("DELETE FROM rmd_passages WHERE collection = ? AND source_id = ?", key)

    def is_current(self, hit: Hit) -> bool:
        self._check_not_writing()
        return bool(self._db.execute(
            "SELECT 1 FROM rmd_passages WHERE collection = ? AND source_id = ? AND revision = ? AND status = 'active'",
            (hit.collection, hit.source_id, hit.revision),
        ).fetchone())

    def search(
        self, collection: str, query: str, *, query_embedding: Embedding | None = None,
        eligible_ids: Iterable[str] | None = None, recency: bool = True, min_similarity: float = 0,
        required_reference: str | None = None, min_lexical_coverage: float = 0,
    ) -> list[Hit]:
        self._check_not_writing()
        collection = _key(collection)
        if isinstance(eligible_ids, (str, bytes)):
            raise TypeError("Pass an iterable of IDs, not a string")
        allowed = None if eligible_ids is None else {_key(sid) for sid in eligible_ids}
        _check_min_similarity(min_similarity)
        _check_filters(required_reference, min_lexical_coverage)
        if required_reference is not None:
            required_reference = str.__str__(required_reference)
        query = _text(query)
        if allowed is not None and not allowed:
            return []
        if self._native is not None and not self._db.in_transaction:
            result = self._native.search(
                collection, query, query_embedding, allowed, recency,
                min_similarity=min_similarity, required_reference=required_reference,
                min_lexical_coverage=min_lexical_coverage,
            )
            if result is not None:
                return [Hit(**row) for row in result]

        words, simple, code_compounds = _parse_query(query)
        if query_embedding is None and not words:
            return []
        space = query_embedding.space if query_embedding is not None else None
        unit = query_embedding._unit() if query_embedding is not None else ()
        qblob = _doubles(unit).tobytes() if unit else b""
        size = len(qblob)
        indexed = allowed is not None and len(allowed) <= _JSON_EACH_LIMIT
        ids_json = json.dumps(list(allowed)) if indexed else None
        use_fts = (
            query_embedding is None
            and bool(words)
            and (allowed is None or len(allowed) > _SMALL_SCOPE_LIMIT)
            and (query.isascii() or _FTS_UNSAFE.search(query) is None)
        )
        ref_clause = " AND instr(p.text, ?) > 0" if required_reference is not None else ""

        started_tx = False
        if not self._db.in_transaction:
            self._db.execute("BEGIN")
            started_tx = True
        try:
            cursor = self._db.cursor()
            if use_fts:
                params: list[object] = [_fts_query(collection, simple, code_compounds), collection]
                if required_reference is not None:
                    params.append(required_reference)
                rows = cursor.execute(
                    "SELECT p.source_id, p.revision, p.text, p.timestamp, NULL "
                    "FROM rmd_fts f JOIN rmd_passages p ON p.revision = f.rowid "
                    f"WHERE rmd_fts MATCH ? AND p.collection = ? AND p.status = 'active'{ref_clause} "
                    "ORDER BY p.revision",
                    params,
                )
            elif indexed:
                expr = "CASE WHEN p.space = ? THEN p.vector END" if space is not None else "NULL"
                params = [collection, ids_json]
                if required_reference is not None:
                    params.append(required_reference)
                if space is not None:
                    params.append(space)
                rows = cursor.execute(
                    "WITH m AS MATERIALIZED ("
                    "SELECT p.revision FROM rmd_passages p "
                    "WHERE p.collection = ? AND +p.status = 'active' "
                    f"AND p.source_id IN (SELECT value FROM json_each(?)){ref_clause} "
                    "ORDER BY +p.revision"
                    ") SELECT p.source_id, p.revision, p.text, p.timestamp, "
                    f"{expr} FROM m JOIN rmd_passages p ON p.revision = m.revision",
                    params,
                )
            else:
                expr = "CASE WHEN p.space = ? THEN p.vector END" if space is not None else "NULL"
                params = [space, collection] if space is not None else [collection]
                if required_reference is not None:
                    params.append(required_reference)
                rows = cursor.execute(
                    f"SELECT p.source_id, p.revision, p.text, p.timestamp, {expr} "
                    f"FROM rmd_passages p WHERE p.collection = ? AND p.status = 'active'{ref_clause} "
                    "ORDER BY p.revision",
                    params,
                )

            def distinct_texts():
                c = self._db.cursor()
                dparams: list[object] = [collection]
                if indexed:
                    scope_sql = "+p.status = 'active' AND p.source_id IN (SELECT value FROM json_each(?))"
                    dparams.append(ids_json)
                else:
                    scope_sql = "p.status = 'active'"
                if required_reference is not None:
                    dparams.append(required_reference)
                if allowed is None or indexed:
                    for (text,) in c.execute(
                        f"SELECT DISTINCT p.text FROM rmd_passages p WHERE p.collection = ? AND {scope_sql}{ref_clause}",
                        dparams,
                    ):
                        yield text
                else:
                    seen: set[str] = set()
                    for sid, text in c.execute(
                        f"SELECT p.source_id, p.text FROM rmd_passages p WHERE p.collection = ? AND {scope_sql}{ref_clause}",
                        dparams,
                    ):
                        if sid in allowed and text not in seen:
                            seen.add(text)
                            yield text

            filter_in_py = allowed is not None and (use_fts or not indexed)
            dot, eps, arr = _DOT, _EPS, array

            def scored():
                for sid, rev, text, ts, raw in rows:
                    if filter_in_py and sid not in allowed:
                        continue
                    if raw is None:
                        sim = 0.0
                    else:
                        if type(raw) is not bytes or len(raw) != size:
                            raise ValueError("Embedding dimensions must match")
                        if raw == qblob:
                            sim = 1.0
                        else:
                            d = dot(unit, _doubles(raw) if _BIG else arr("d", raw))
                            sim = (1.0 if d > 1.0 else -1.0 if d < -1.0 else d) if (d > eps or d < -eps) else 0.0
                    yield Candidate((sid, rev, text, ts), text, ts, sim)

            ranked = rank(
                query, scored(), recency=recency, min_similarity=min_similarity,
                distinct_texts=distinct_texts(), required_reference=required_reference,
                min_lexical_coverage=min_lexical_coverage,
            )
            return [Hit(collection, *row) for row in ranked]
        finally:
            if started_tx and self._db.in_transaction:
                self._db.rollback()
