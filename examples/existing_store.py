from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    text: str
    revision: int
    similarity: float = 0.0


Snapshot = Mapping[str, Passage]
Ranker = Callable[[str, Snapshot], list[str]]


def keyword_search(query: str, snapshot: Snapshot) -> list[str]:
    terms = set(query.casefold().split())
    hits = [key for key, row in snapshot.items() if terms.intersection(row.text.casefold().split())]
    return hits[:5]


def hybrid_search(query: str, snapshot: Snapshot) -> list[str]:
    from rmd import Candidate, rank

    rows = (Candidate(key, row.text, similarity=row.similarity) for key, row in snapshot.items())
    return rank(query, rows)


@dataclass(frozen=True)
class Hit:
    key: str
    revision: int


@dataclass
class Host:
    records: dict[str, Passage]
    allowed: set[str]

    def eligible(self) -> dict[str, Passage]:
        return {key: row for key, row in self.records.items() if key in self.allowed}

    def search(self, query: str, ranker: Ranker = keyword_search) -> list[Hit]:
        snapshot = self.eligible()
        ids = ranker(query, snapshot)
        return [Hit(key, snapshot[key].revision) for key in ids if key in snapshot]

    def resolve(self, hits: list[Hit]) -> list[str]:
        results = []
        for hit in hits:
            current = self.records.get(hit.key)
            if hit.key in self.allowed and current is not None and current.revision == hit.revision:
                results.append(current.text)
        return results

    def compare(self, queries: Iterable[str]) -> dict[str, int]:
        totals = {"comparisons": 0, "different_orders_or_ids": 0}
        for query in queries:
            snapshot = self.eligible()
            existing = keyword_search(query, snapshot)
            proposed = hybrid_search(query, snapshot)
            totals["comparisons"] += 1
            totals["different_orders_or_ids"] += int(existing != proposed)
        return totals


if __name__ == "__main__":
    host = Host(
        {
            "guide": Passage("Lamp replacement", 1, 0.9),
            "part": Passage("Bulb for fixture LX-20", 1),
            "excluded": Passage("LX-20 discontinued", 1, 0.99),
        },
        {"guide", "part"},
    )
    query = "LX-20 replacement"
    print(host.compare([query, "lamp", "lighting"]))
    pending = host.search(query, hybrid_search)
    host.allowed.remove("part")
    assert host.resolve(pending) == ["Lamp replacement"]
    assert host.resolve(host.search(query)) == ["Lamp replacement"]
