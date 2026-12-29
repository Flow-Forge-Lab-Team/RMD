import json
import subprocess
from pathlib import Path

from .matching import Embedding


class NativeSearch:
    def __init__(self, binary: str | Path, database: str):
        self._command = (binary, database)
        self._process = None

    def close(self):
        if self._process is not None:
            process, self._process = self._process, None
            with process:
                process.stdin.close()

    def search(
        self, collection: str, text: str, embedding: Embedding | None, ids: set[str] | None, recency: bool,
    ) -> list[dict] | None:
        if not text.isascii() or any(not (c.isalnum() or c in " \r\n\t") for c in text):
            return None
        if len(set(text.lower().split())) > 64:
            return None
        request = json.dumps({
            "collection": collection, "text": text, "recency": bool(recency),
            "eligible_ids": list(ids) if ids is not None else None,
            "space": embedding.space if embedding else None,
            "vector": list(map(float, embedding.values)) if embedding else None,
        }, ensure_ascii=False).encode()
        if len(request) > 4194304:
            return None
        if self._process is None:
            self._process = subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        process = self._process
        try:
            process.stdin.write(request + b"\n")
            process.stdin.flush()
            response = process.stdout.readline()
        except BrokenPipeError:
            response = b""
        if not response:
            status = process.wait()
            self.close()
            if status == 3:
                return None
            raise RuntimeError(f"Native search exited without a result (status {status})")
        rows = json.loads(response)
        if rows is None:
            return None
        if not isinstance(rows, list) or len(rows) > 5 or any(
            row["collection"] != collection or (ids is not None and row["source_id"] not in ids)
            for row in rows
        ):
            raise RuntimeError("Invalid native search results")
        return rows
