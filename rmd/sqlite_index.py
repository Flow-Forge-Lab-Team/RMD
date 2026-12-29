from array import array
import json
import math
import sqlite3
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .matching import Embedding, _check_min_similarity, _cosine
from .ranking import Candidate, _check_filters, rank

_BIG = sys.byteorder == "big"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS rmd_spaces (space TEXT PRIMARY KEY, dimensions INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rmd_passages (
    revision INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT NOT NULL, source_id TEXT NOT NULL,
    text TEXT NOT NULL, timestamp REAL NOT NULL, status TEXT NOT NULL, space TEXT, vector BLOB,
    embedding_version INTEGER NOT NULL DEFAULT 0, UNIQUE (collection, source_id)
);
CREATE INDEX IF NOT EXISTS rmd_active_revisions ON rmd_passages (collection, status, revision);
"""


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
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Collection and source ID must be nonempty strings")
    return value


def _revision(value: int) -> int:
    if type(value) is not int or not 0 < value < 2**63:
        raise ValueError("Invalid revision")
    return value


def _doubles(data) -> array:
    buf = array("d", data)
    if _BIG:
        buf.byteswap()
    return buf


def _needs_upgrade(db: sqlite3.Connection) -> bool:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, 1, 2):
        raise ValueError("Unsupported SQLite index version")
    return version < 2


def _upgrade(db: sqlite3.Connection) -> None:
    with db:
        db.executescript("BEGIN IMMEDIATE;" + _SCHEMA)
        if not _needs_upgrade(db):
            return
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
                    vector = _doubles(Embedding(space, tuple(values))._unit()).tobytes()
                if vector is not None and (
                    not isinstance(vector, bytes) or not dimensions or len(vector) != 8 * dimensions
                ):
                    raise ValueError("Embedding dimensions must match")
                if clear or convert:
                    db.execute(f"UPDATE rmd_passages SET vector = ?{clear} WHERE revision = ?", (vector, revision))
            last = rows[-1][0]
        for event in ("INSERT", "UPDATE"):
            db.execute(
                f"CREATE TRIGGER rmd_binary_{event} BEFORE {event} ON rmd_passages "
                "WHEN typeof(NEW.vector) NOT IN ('null', 'blob') "
                "BEGIN SELECT RAISE(ABORT, 'RMD requires binary vectors. Upgrade the writer.'); END"
            )
        db.execute("PRAGMA user_version = 2")


class SQLiteIndex:
    def __init__(self, path: str | Path, *, search_binary: str | Path | None = None):
        self._native = None
        self._db = sqlite3.connect(path)
        try:
            if _needs_upgrade(self._db):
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
        self._db.close()
        if self._native is not None:
            self._native.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _require_revision(self, key: tuple[str, str], revision: int) -> None:
        _revision(revision)
        self._db.execute("BEGIN IMMEDIATE")
        if not self._db.execute(
            "SELECT 1 FROM rmd_passages WHERE collection = ? AND source_id = ? AND revision = ?",
            (*key, revision),
        ).fetchone():
            raise RevisionConflict("Passage is missing or has changed")

    def _check_space(self, space: str, dimensions: int, *, register: bool) -> None:
        if register:
            self._db.execute("INSERT OR IGNORE INTO rmd_spaces VALUES (?, ?)", (space, dimensions))
        stored = self._db.execute("SELECT dimensions FROM rmd_spaces WHERE space = ?", (space,)).fetchone()
        if stored is not None and stored[0] != dimensions:
            raise ValueError("Embedding dimensions must match")

    def put(
        self, collection: str, source_id: str, text: str, *, timestamp: float = 0,
        status: str = "active", embedding: Embedding | None = None, expected_revision: int | None = None,
    ) -> int:
        key = (_key(collection), _key(source_id))
        if not isinstance(text, str) or not isinstance(status, str):
            raise ValueError("Text and status must be strings")
        if not math.isfinite(timestamp):
            raise ValueError("Timestamp must be finite")
        space = vector = None
        with self._db:
            if expected_revision is not None:
                self._require_revision(key, expected_revision)
            if embedding is not None:
                self._check_space(embedding.space, len(embedding.values), register=True)
                space, vector = embedding.space, _doubles(embedding._unit()).tobytes()
            return self._db.execute(
                "INSERT OR REPLACE INTO rmd_passages "
                "(collection, source_id, text, timestamp, status, space, vector) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (*key, text, timestamp, status, space, vector),
            ).lastrowid

    def embed(
        self, collection: str, *, eligible: Mapping[str, int], space: str,
        callback: Callable[[dict[int, str]], Mapping[int, Embedding]], batch_size: int = 32,
    ) -> int:
        _key(collection)
        _key(space)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        if not isinstance(eligible, Mapping):
            raise TypeError("Pass a mapping of source IDs to revisions")
        selected = [(_key(sid), _revision(rev)) for sid, rev in eligible.items()]
        db, written = self._db, 0
        for start in range(0, len(selected), batch_size):
            texts, snapshots = {}, {}
            for sid, rev in selected[start:start + batch_size]:
                row = db.execute(
                    "SELECT text, embedding_version FROM rmd_passages "
                    "WHERE collection = ? AND source_id = ? AND revision = ? AND status = 'active' AND space IS NOT ?",
                    (collection, sid, rev, space),
                ).fetchone()
                if row is not None:
                    texts[rev], snapshots[rev] = row[0], (sid, row[1])
            if not texts:
                continue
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
            with db:
                db.execute("BEGIN IMMEDIATE")
                self._check_space(space, dim, register=False)
                updated = 0
                for rev, (sid, ver) in snapshots.items():
                    updated += db.execute(
                        "UPDATE rmd_passages SET space = ?, vector = ?, embedding_version = embedding_version + 1 "
                        "WHERE collection = ? AND source_id = ? AND revision = ? AND status = 'active' AND embedding_version = ?",
                        (space, _doubles(vectors[rev]._unit()).tobytes(), collection, sid, rev, ver),
                    ).rowcount
                if updated:
                    self._check_space(space, dim, register=True)
                written += updated
        return written

    def remove(self, collection: str, source_id: str, *, expected_revision: int | None = None) -> None:
        key = (_key(collection), _key(source_id))
        with self._db:
            if expected_revision is not None:
                self._require_revision(key, expected_revision)
            self._db.execute("DELETE FROM rmd_passages WHERE collection = ? AND source_id = ?", key)

    def is_current(self, hit: Hit) -> bool:
        return bool(self._db.execute(
            "SELECT 1 FROM rmd_passages WHERE collection = ? AND source_id = ? AND revision = ? AND status = 'active'",
            (hit.collection, hit.source_id, hit.revision),
        ).fetchone())

    def search(
        self, collection: str, query: str, *, query_embedding: Embedding | None = None,
        eligible_ids: Iterable[str] | None = None, recency: bool = True, min_similarity: float = 0,
        required_reference: str | None = None, min_lexical_coverage: float = 0,
    ) -> list[Hit]:
        _key(collection)
        if isinstance(eligible_ids, (str, bytes)):
            raise TypeError("Pass an iterable of IDs, not a string")
        allowed = None if eligible_ids is None else set(map(_key, eligible_ids))
        _check_min_similarity(min_similarity)
        _check_filters(required_reference, min_lexical_coverage)
        if allowed is not None and not allowed:
            return []
        cursor = self._db.cursor()
        if (
            self._native is not None and required_reference is None
            and not min_similarity and not min_lexical_coverage and not self._db.in_transaction
        ):
            result = self._native.search(collection, query, query_embedding, allowed, recency)
            if result is not None:
                return [Hit(**row) for row in result]
        space = query_embedding.space if query_embedding is not None else None
        unit = query_embedding._unit() if query_embedding is not None else ()
        qblob = _doubles(unit).tobytes() if unit else b""
        size = len(qblob)
        expr = "CASE WHEN space = ? THEN vector END" if space is not None else "NULL"
        params: list[object] = [space, collection] if space is not None else [collection]
        indexed = allowed is not None and len(allowed) <= min(
            self._db.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) - 2, 512
        )
        if indexed:
            clause = "+status = 'active' AND source_id IN (" + ",".join("?" * len(allowed)) + ") ORDER BY +revision"
            params.extend(map(str.__str__, allowed))
        else:
            clause = "status = 'active' ORDER BY revision"
        rows = cursor.execute(
            f"SELECT source_id, revision, text, timestamp, {expr} FROM rmd_passages WHERE collection = ? AND {clause}",
            params,
        )

        def scored():
            for sid, rev, text, ts, raw in rows:
                if allowed is not None and sid not in allowed:
                    continue
                if raw is None:
                    sim = 0.0
                else:
                    if type(raw) is not bytes or len(raw) != size:
                        raise ValueError("Embedding dimensions must match")
                    sim = 1.0 if raw == qblob else _cosine(unit, _doubles(raw))
                yield Candidate((sid, rev, text, ts), text, ts, sim)

        ranked = rank(
            query, scored(), recency=recency, min_similarity=min_similarity,
            required_reference=required_reference, min_lexical_coverage=min_lexical_coverage,
        )
        return [Hit(collection, *row) for row in ranked]
