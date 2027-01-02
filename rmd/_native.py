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
                try:
                    process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass

    def search(
        self, collection: str, text: str, embedding: Embedding | None, ids: set[str] | None, recency: bool,
        *, min_similarity: float = 0, required_reference: str | None = None, min_lexical_coverage: float = 0,
    ) -> list[dict] | None:
        if not text.isascii() or (required_reference is not None and not required_reference.isascii()):
            return None
        payload = {
            "collection": collection, "text": text, "recency": bool(recency),
            "eligible_ids": list(ids) if ids is not None else None,
            "space": embedding.space if embedding else None,
            "vector": list(map(float, embedding.values)) if embedding else None,
            "min_similarity": float(min_similarity),
            "required_reference": required_reference,
            "min_lexical_coverage": float(min_lexical_coverage),
        }
        request = json.dumps(payload, ensure_ascii=False).encode()
        if len(request) > 4194304:
            return None
        if self._process is None:
            self._process = subprocess.Popen(
                self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        process = self._process
        try:
            process.stdin.write(request + b"\n")
            process.stdin.flush()
            response = process.stdout.readline()
        except (BrokenPipeError, OSError):
            response = b""
        if not response:
            detail = process.stderr.read().decode(errors="replace").strip()
            status = process.wait()
            self.close()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"Native search exited without a result (status {status}){suffix}")
        rows = json.loads(response)
        if rows is None:
            return None
        if not isinstance(rows, list) or len(rows) > 5 or any(
            row["collection"] != collection or (ids is not None and row["source_id"] not in ids)
            for row in rows
        ):
            raise RuntimeError("Invalid native search results")
        return rows
