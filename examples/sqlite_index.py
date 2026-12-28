from pathlib import Path
from tempfile import TemporaryDirectory

from rmd import Embedding, SQLiteIndex


def main():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "demo.db"
        vector = Embedding("demo-v1", (1, 0))
        with SQLiteIndex(path) as index:
            revision = index.put("workshop", "guide", "Fix a bike")
            index.put("workshop", "parts", "Bicycle parts")
            index.put("workshop", "draft", "Bicycle draft", status="draft")
            index.put("archive", "guide", "Bicycle history", embedding=vector)

        with SQLiteIndex(path) as index:
            def synthetic(texts):
                return {key: vector for key, text in texts.items() if text == "Fix a bike"}

            for expected in (1, 0):
                written = index.embed(
                    "workshop", eligible={"guide": revision}, space="demo-v1",
                    callback=synthetic, batch_size=8,
                )
                assert written == expected

            allowed = {"guide", "parts", "draft"}
            hits = index.search(
                "workshop", "repair bicycle", query_embedding=vector, eligible_ids=allowed
            )
            assert [hit.source_id for hit in hits] == ["guide", "parts"]
            for hit in hits:
                if hit.source_id in allowed and index.is_current(hit):
                    print(hit.source_id, hit.text)
            index.remove("workshop", "guide")
            assert not index.is_current(hits[0])


if __name__ == "__main__":
    main()
