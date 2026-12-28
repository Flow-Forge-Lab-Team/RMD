import json
import math
import sqlite3
from collections.abc import Iterable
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
                    UNIQUE (collection, source_id)
                );
            """)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def put(
        self,
        collection: str,
        source_id: str,
        text: str,
        *,
        timestamp: float = 0,
        status: str = "active",
        embedding: Embedding | None = None,
    ) -> int:
        key = (_key(collection), _key(source_id))
        if not isinstance(text, str) or not isinstance(status, str):
            raise ValueError("Text and status must be strings")
        if not math.isfinite(timestamp):
            raise ValueError("Timestamp must be finite")
        space = vector = None
        with self._db:
            if embedding is not None:
                space = embedding.space
                dimensions = len(embedding.values)
                self._db.execute(
                    "INSERT OR IGNORE INTO rmd_spaces VALUES (?, ?)", (space, dimensions)
                )
                stored, = self._db.execute(
                    "SELECT dimensions FROM rmd_spaces WHERE space = ?", (space,)
                ).fetchone()
                if stored != dimensions:
                    raise ValueError("Embedding dimensions must match")
                vector = json.dumps(embedding.values)
            cursor = self._db.execute(
                """INSERT OR REPLACE INTO rmd_passages
                   (collection, source_id, text, timestamp, status, space, vector)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (*key, text, timestamp, status, space, vector),
            )
            return cursor.lastrowid

    def remove(self, collection: str, source_id: str) -> None:
        with self._db:
            self._db.execute(
                "DELETE FROM rmd_passages WHERE collection = ? AND source_id = ?",
                (_key(collection), _key(source_id)),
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
        rows = self._db.execute(
            """SELECT source_id, revision, text, timestamp,
                      CASE WHEN space = ? THEN vector END
               FROM rmd_passages WHERE collection = ? AND status = 'active'
               ORDER BY revision""",
            (space, collection),
        )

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
