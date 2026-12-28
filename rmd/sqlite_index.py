import json
import math
import sqlite3
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .matching import Embedding, match
from .ranking import Candidate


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


def _validate_revision(revision: int) -> None:
    if type(revision) is not int or not 0 < revision < 2**63:
        raise ValueError("Invalid revision")


class RevisionConflict(Exception):
    pass


class SQLiteIndex:
    def __init__(self, path: str | Path):
        self._db = sqlite3.connect(path)
        try:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS rmd_spaces (
                    space TEXT PRIMARY KEY,
                    dimensions INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rmd_passages (
                    revision INTEGER PRIMARY KEY AUTOINCREMENT,
                    collection TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    status TEXT NOT NULL,
                    space TEXT,
                    vector TEXT,
                    embedding_version INTEGER NOT NULL DEFAULT 0,
                    UNIQUE (collection, source_id)
                );
            """)
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                columns = self._db.execute("PRAGMA table_info(rmd_passages)")
                if "embedding_version" not in {row[1] for row in columns}:
                    self._db.execute(
                        "ALTER TABLE rmd_passages ADD COLUMN embedding_version INTEGER NOT NULL DEFAULT 0"
                    )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _require_revision(self, key: tuple[str, str], revision: int) -> None:
        _validate_revision(revision)
        self._db.execute("BEGIN IMMEDIATE")
        current = self._db.execute(
            """SELECT 1 FROM rmd_passages
               WHERE collection = ? AND source_id = ? AND revision = ?""",
            (*key, revision),
        ).fetchone()
        if current is None:
            raise RevisionConflict("Passage is missing or has changed")

    def put(
        self,
        collection: str,
        source_id: str,
        text: str,
        *,
        timestamp: float = 0,
        status: str = "active",
        embedding: Embedding | None = None,
        expected_revision: int | None = None,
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
                space = embedding.space
                self._check_space(space, len(embedding.values), register=True)
                vector = json.dumps(embedding.values)
            cursor = self._db.execute(
                """INSERT OR REPLACE INTO rmd_passages
                   (collection, source_id, text, timestamp, status, space, vector)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (*key, text, timestamp, status, space, vector),
            )
            return cursor.lastrowid

    def _check_space(self, space: str, dimensions: int, *, register: bool) -> None:
        if register:
            self._db.execute(
                "INSERT OR IGNORE INTO rmd_spaces VALUES (?, ?)", (space, dimensions)
            )
        stored = self._db.execute(
            "SELECT dimensions FROM rmd_spaces WHERE space = ?", (space,)
        ).fetchone()
        if stored is not None and stored[0] != dimensions:
            raise ValueError("Embedding dimensions must match")

    def embed(
        self,
        collection: str,
        *,
        eligible: Mapping[str, int],
        space: str,
        callback: Callable[[dict[int, str]], Mapping[int, Embedding]],
        batch_size: int = 32,
    ) -> int:
        _key(collection)
        if not isinstance(space, str) or not space.strip():
            raise ValueError("Embedding space must be nonempty")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        if not isinstance(eligible, Mapping):
            raise TypeError("Pass a mapping of source IDs to revisions")
        selected = list(eligible.items())
        for source_id, revision in selected:
            _key(source_id)
            _validate_revision(revision)

        written = 0
        for start in range(0, len(selected), batch_size):
            texts = {}
            snapshots = {}
            for source_id, revision in selected[start:start + batch_size]:
                row = self._db.execute(
                    """SELECT text, embedding_version FROM rmd_passages
                       WHERE collection = ? AND source_id = ? AND revision = ?
                         AND status = 'active' AND space IS NOT ?""",
                    (collection, source_id, revision, space),
                ).fetchone()
                if row is not None:
                    texts[revision] = row[0]
                    snapshots[revision] = (source_id, row[1])
            if not texts:
                continue
            response = callback(texts)
            if not isinstance(response, Mapping):
                raise ValueError("Expected embeddings keyed by revision")
            vectors = dict(response)
            if vectors.keys() != snapshots.keys() or any(type(k) is not int for k in vectors):
                raise ValueError("Embedding revisions must match the batch")
            if any(not isinstance(v, Embedding) or v.space != space for v in vectors.values()):
                raise ValueError("Expected embeddings in the requested space")
            dimensions = {len(v.values) for v in vectors.values()}
            if len(dimensions) != 1:
                raise ValueError("Embedding dimensions must match")

            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                updates = []
                for revision, (source_id, version) in snapshots.items():
                    current = self._db.execute(
                        """SELECT 1 FROM rmd_passages
                           WHERE collection = ? AND source_id = ? AND revision = ?
                             AND status = 'active' AND embedding_version = ?""",
                        (collection, source_id, revision, version),
                    ).fetchone()
                    if current:
                        updates.append((space, json.dumps(vectors[revision].values), revision))
                self._check_space(space, dimensions.pop(), register=bool(updates))
                if updates:
                    self._db.executemany(
                        """UPDATE rmd_passages SET space = ?, vector = ?,
                                  embedding_version = embedding_version + 1
                           WHERE revision = ?""",
                        updates,
                    )
                    written += len(updates)
        return written

    def remove(
        self, collection: str, source_id: str, *, expected_revision: int | None = None
    ) -> None:
        key = (_key(collection), _key(source_id))
        with self._db:
            if expected_revision is not None:
                self._require_revision(key, expected_revision)
            self._db.execute(
                "DELETE FROM rmd_passages WHERE collection = ? AND source_id = ?", key
            )

    def is_current(self, hit: Hit) -> bool:
        return self._db.execute(
            """SELECT 1 FROM rmd_passages
               WHERE collection = ? AND source_id = ? AND revision = ? AND status = 'active'""",
            (hit.collection, hit.source_id, hit.revision),
        ).fetchone() is not None

    def search(
        self,
        collection: str,
        query: str,
        *,
        query_embedding: Embedding | None = None,
        eligible_ids: Iterable[str] | None = None,
        recency: bool = True,
        min_similarity: float = 0,
    ) -> list[Hit]:
        _key(collection)
        if isinstance(eligible_ids, (str, bytes)):
            raise TypeError("Pass an iterable of IDs, not a string")
        allowed = None if eligible_ids is None else set(map(_key, eligible_ids))
        if allowed is not None and not allowed:
            return match(query, query_embedding, (), min_similarity=min_similarity)
        space = query_embedding.space if query_embedding is not None else None
        sql = """SELECT source_id, revision, text, timestamp,
                        CASE WHEN space = ? THEN vector END
                 FROM rmd_passages WHERE collection = ? AND status = 'active'"""
        parameters = [space, collection]
        if allowed is not None:
            available = self._db.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) - len(parameters)
            if len(allowed) <= min(available, 512):
                placeholders = ",".join("?" for _ in allowed)
                sql += f" AND source_id IN ({placeholders})"
                parameters.extend(allowed)
        rows = self._db.execute(sql + " ORDER BY revision", parameters)

        def candidates():
            for source_id, revision, text, timestamp, vector in rows:
                if allowed is not None and source_id not in allowed:
                    continue
                hit = Hit(collection, source_id, revision, text, timestamp)
                embedding = Embedding(space, tuple(json.loads(vector))) if vector else None
                yield Candidate(hit, text, timestamp), embedding

        return match(
            query, query_embedding, candidates(), recency=recency, min_similarity=min_similarity
        )
