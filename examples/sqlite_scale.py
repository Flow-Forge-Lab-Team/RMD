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


def populate(index, size, query):
    rng = Random(843)
    norm = math.hypot(*query.values)
    scores = {}
    write_seconds = 0
    for i in range(size):
        key = str(i)
        vector = Embedding(query.space, tuple(rng.random() for _ in query.values))
        dot = math.fsum(x * y for x, y in zip(query.values, vector.values))
        scores[key] = dot / (norm * math.hypot(*vector.values))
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


def benchmark(size=1000, samples=20):
    if size < 10 or samples < 1:
        raise ValueError("Use at least 10 rows and one timed sample")
    rng = Random(29)
    query = Embedding("scale-v1", tuple(rng.random() for _ in range(384)))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "scale.db"
        with SQLiteIndex(path) as index:
            scores, seconds = populate(index, size, query)
        results = {
            "rows": size, "samples": samples, "write_seconds": round(seconds, 4),
            "database_bytes": path.stat().st_size,
        }
        with SQLiteIndex(path) as index:
            results["keyword"] = measure(
                lambda: index.search("lab", "beacon0"), ["0"], samples
            )
            for label, count in (("one", 1), ("tenth", size // 10), ("full", size)):
                scope = None if count == size else {str(i) for i in range(count)}
                expected = sorted((str(i) for i in range(count)), key=scores.get, reverse=True)[:5]

                def search():
                    return index.search(
                        "lab", "alignment", eligible_ids=scope, query_embedding=query, recency=False
                    )

                results[label] = measure(search, expected, samples)
        results["peak_rss_bytes"] = peak_rss_bytes()
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.rows, args.samples), indent=2))
