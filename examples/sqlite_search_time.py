from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from rmd import Embedding, SQLiteIndex


def main():
    rng = Random(909)
    vector = Embedding("test-v1", tuple(rng.random() for _ in range(384)))
    with TemporaryDirectory() as folder, SQLiteIndex(Path(folder) / "test.db") as index:
        for i in range(5000):
            index.put("demo", str(i), f"tool {i} for checking beacon CZ-{i}", embedding=vector)
        for label, selection in (("one ID", {"10"}), ("full collection", None)):
            times = []
            for _ in range(5):
                start = perf_counter()
                hits = index.search("demo", "CZ-10", query_embedding=vector, eligible_ids=selection)
                times.append(perf_counter() - start)
                assert hits[0].source_id == "10"
            print(f"{label} median {median(times) * 1000:.2f} ms")


if __name__ == "__main__":
    main()
