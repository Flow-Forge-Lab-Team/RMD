from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from rmd import Embedding, Evidence, SQLiteIndex, decide


QUERY = "repair bicycle"
VECTOR = Embedding("workshop-v1", (1, 0))


def embed_locally(texts):
    return {
        revision: VECTOR if "Fix a bike" in text else Embedding(VECTOR.space, (0, 1))
        for revision, text in texts.items()
    }


def current_evidence(index, hits, allowed):
    return [
        Evidence(hit.source_id, hit.text)
        for hit in hits
        if hit.collection == "workshop" and hit.source_id in allowed and index.is_current(hit)
    ]


def advise(query, evidence, as_of):
    for item in evidence:
        if query == QUERY and item.text.startswith("Fix a bike at bench "):
            return {"recommendation": "answer", "supporting_ids": [item.source_id]}
    return {"recommendation": "abstain"}


def main():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "demo.db"
        with SQLiteIndex(path) as index:
            revision = index.put("workshop", "guide", "Fix a bike at bench 2")
            index.put("workshop", "parts", "Bicycle parts in bin 4")
            index.put("workshop", "restricted", "Bicycle repair logs")

        with SQLiteIndex(path) as index:
            allowed = {"guide", "parts"}
            for run in ("First pass", "Retry"):
                written = index.embed(
                    "workshop", eligible={"guide": revision}, space=VECTOR.space,
                    callback=embed_locally, batch_size=8,
                )
                print(f"{run} vectors saved: {written}")

            fallback = index.search("workshop", QUERY, eligible_ids=allowed)
            print("Keywords only:", [hit.source_id for hit in fallback])
            hits = index.search("workshop", QUERY, query_embedding=VECTOR, eligible_ids=allowed)
            print("Hybrid:", [hit.source_id for hit in hits])

            allowed.remove("parts")
            evidence = current_evidence(index, hits, allowed)
            for item in evidence:
                print(item.source_id, item.text)
            advice = decide(QUERY, evidence, as_of=date(2026, 1, 1), decision_fn=advise)
            print("Optional advice:", advice)

            updated = index.put(
                "workshop", "guide", "Fix a bike at bench 3", expected_revision=revision
            )
            print("Old evidence after correction:", current_evidence(index, hits, allowed))
            corrected = index.search("workshop", "bike", eligible_ids=allowed)
            for item in current_evidence(index, corrected, allowed):
                print(item.source_id, item.text)

            index.remove("workshop", "guide", expected_revision=updated)
            print("Evidence after removal:", current_evidence(index, corrected, allowed))
            print("Fresh search:", index.search("workshop", "bike", eligible_ids=allowed))


if __name__ == "__main__":
    main()
