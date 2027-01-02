import argparse
import json
import math
import sys
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from rmd import Embedding, SQLiteIndex


def peak_rss_bytes():
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def _unit(values):
    scale = max(abs(x) for x in values)
    scaled = [x / scale for x in values]
    norm = math.hypot(*scaled)
    return [x / norm for x in scaled]


def populate(index, size, query, *, batch=False):
    rng = Random(843)
    q_unit = _unit(query.values)
    scores = {}
    write_seconds = 0
    if batch:
        superseded = []
        active = []
        reinsert = []
        for i in range(size):
            key = str(i)
            vector = Embedding(query.space, tuple(rng.random() for _ in query.values))
            v_unit = _unit(vector.values)
            scores[key] = math.fsum(x * y for x, y in zip(q_unit, v_unit))
            text = f"Service log for beacon{i}. Check the reflector and calibrate the sensor at station {i % 89}."
            if i % 100 == 0:
                superseded.append((key, "Superseded instructions", 0, "active", query))
            active.append((key, text, 0, "active", vector))
            if i % 100 == 1:
                reinsert.append((key, text, 0, "active", vector))
        start = perf_counter()
        if superseded:
            index.put_many("lab", superseded)
        index.put_many("lab", active)
        for key, _, _, _, _ in reinsert:
            index.remove("lab", key)
        if reinsert:
            index.put_many("lab", reinsert)
        write_seconds = perf_counter() - start
    else:
        for i in range(size):
            key = str(i)
            vector = Embedding(query.space, tuple(rng.random() for _ in query.values))
            v_unit = _unit(vector.values)
            scores[key] = math.fsum(x * y for x, y in zip(q_unit, v_unit))
            text = f"Service log for beacon{i}. Check the reflector and calibrate the sensor at station {i % 89}."
            start = perf_counter()
            if i % 100 == 0:
                index.put("lab", key, "Superseded instructions", embedding=query)
            index.put("lab", key, text, embedding=vector)
            if i % 100 == 1:
                index.remove("lab", key)
                index.put("lab", key, text, embedding=vector)
            write_seconds += perf_counter() - start
    index.put("lab", "draft", "beacon0 draft", embedding=query, status="draft")
    index.put("other", "remote", "beacon0 elsewhere", embedding=query)
    return scores, write_seconds


def measure(search, expected, samples):
    times = []
    for iteration in range(samples + 1):
        start = perf_counter()
        hits = search()
        elapsed = perf_counter() - start
        ids = [hit.source_id for hit in hits]
        if ids != expected or any(hit.collection != "lab" for hit in hits):
            raise ValueError(f"Expected lab IDs {expected}, received {ids}")
        if iteration:
            times.append(elapsed * 1000)
    return {
        "ids": expected,
        "p50_ms": round(median(times), 4),
        "p95_ms": round(sorted(times)[math.ceil(0.95 * samples) - 1], 4),
    }


def benchmark(size=1000, samples=20, *, search_binary=None, min_similarity=0, batch=False):
    if size < 10 or samples < 1:
        raise ValueError("Use at least 10 rows and one timed sample")
    rng = Random(29)
    query = Embedding("scale-v1", tuple(rng.random() for _ in range(384)))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "scale.db"
        with SQLiteIndex(path) as index:
            scores, seconds = populate(index, size, query, batch=batch)
        results = {
            "rows": size, "samples": samples, "write_seconds": round(seconds, 4),
            "database_bytes": path.stat().st_size,
        }
        with SQLiteIndex(path, search_binary=search_binary) as index:
            results["keyword"] = measure(
                lambda: index.search("lab", "beacon0"), ["0"], samples
            )
            for label, count in (("one", 1), ("tenth", size // 10), ("full", size)):
                scope = None if count == size else {str(i) for i in range(count)}
                expected = sorted(
                    (str(i) for i in range(count) if scores[str(i)] > 0 and scores[str(i)] >= min_similarity),
                    key=scores.get,
                    reverse=True,
                )[:5]

                def search():
                    return index.search(
                        "lab", "alignment", eligible_ids=scope, query_embedding=query,
                        recency=False, min_similarity=min_similarity,
                    )

                results[label] = measure(search, expected, samples)
        results["peak_rss_bytes"] = peak_rss_bytes()
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--binary", default=None)
    parser.add_argument("--min-similarity", type=float, default=0)
    parser.add_argument("--batch", action="store_true")
    args = parser.parse_args()
    print(json.dumps(
        benchmark(
            args.rows, args.samples, search_binary=args.binary,
            min_similarity=args.min_similarity, batch=args.batch,
        ),
        indent=2,
    ))
