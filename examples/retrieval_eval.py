from dataclasses import dataclass
from pathlib import Path
from zlib import crc32

from examples.retrieval_corpus import CALIBRATION, EVALUATION
from rmd import Embedding, SQLiteIndex, tokens


SYNONYMS = {
    word: group[0]
    for group in (
        ("repair", "fix"), ("inspect", "check", "verify", "test"),
        ("freight", "cargo"), ("lift", "elevator"), ("bay", "dock"),
        ("motor", "engine"), ("boat", "vessel"), ("fuel", "petrol"),
        ("emergency", "distress"), ("cabin", "lodge"), ("heater", "furnace"),
        ("shelter", "refuge"), ("trail", "path"), ("forest", "woodland"),
    )
    for word in group
}


def embed(text):
    values = [0] * 128
    for term in tokens(text):
        values[crc32(SYNONYMS.get(term, term).encode()) % len(values)] += 1
    return Embedding("toy-synonyms", tuple(values))


def populate(index, corpus):
    for time, (key, text) in enumerate(corpus.passages.items()):
        index.put(corpus.collection, key, text, timestamp=time, embedding=embed(text))
    index.put(corpus.collection, "old", corpus.archived, status="archived",
              timestamp=100, embedding=embed(corpus.archived))
    index.put(corpus.collection, "private", corpus.restricted,
              timestamp=100, embedding=embed(corpus.restricted))


@dataclass
class Scores:
    count: int = 0
    recall: float = 0
    first: int = 0
    unanswerable: int = 0
    false_positives: int = 0

    def add(self, ids, relevant):
        if relevant:
            self.count += 1
            self.recall += len(set(ids[:5]).intersection(relevant)) / len(relevant)
            self.first += bool(ids) and ids[0] in relevant
        else:
            self.unanswerable += 1
            self.false_positives += bool(ids)

    def summary(self):
        return (f"macro recall@5 {self.recall / self.count:.2%}, "
                f"first-hit accuracy {self.first}/{self.count} ({self.first / self.count:.2%})")


def evaluate(index, corpora, mode, threshold):
    total = Scores()
    families = {}
    for corpus in corpora:
        scope = (*corpus.passages, "old")
        for family, query, relevant in corpus.cases:
            hits = index.search(
                corpus.collection, "" if mode == "semantic-only" else query,
                query_embedding=None if mode == "keyword" else embed(query),
                eligible_ids=scope, min_similarity=threshold,
            )
            for hit in hits:
                if (hit.collection != corpus.collection
                        or corpus.passages.get(hit.source_id) != hit.text):
                    raise ValueError(f"{mode} {query}: forbidden hit {hit.collection}/{hit.source_id}")
            if len({hit.text for hit in hits}) != len(hits):
                raise ValueError(f"{mode} {query}: duplicate text")
            ids = [hit.source_id for hit in hits]
            total.add(ids, relevant)
            if relevant:
                families.setdefault(family, Scores()).add(ids, relevant)
    return total, families


def calibrate(index):
    def objective(threshold):
        scores, _ = evaluate(index, (CALIBRATION,), "semantic-only", threshold)
        return scores.first / scores.count - scores.false_positives / scores.unanswerable

    return max((0, 0.2, 0.4, 0.6, 0.8, 1), key=objective)


def report():
    with SQLiteIndex(":memory:") as index:
        populate(index, CALIBRATION)
        threshold = calibrate(index)
        lines = [f"Calibrated minimum cosine similarity: {threshold:.2f}"]
        for corpus in EVALUATION:
            populate(index, corpus)
        for mode in ("keyword", "semantic-only", "hybrid"):
            total, families = evaluate(index, EVALUATION, mode, threshold)
            lines.append(f"\n{mode}: {total.summary()}")
            for family, scores in families.items():
                lines.append(f"  {family}: {scores.summary()}")
            lines.append(f"  unanswerable false positives: {total.false_positives}/{total.unanswerable} "
                         f"({total.false_positives / total.unanswerable:.2%})")
            lines.append("  forbidden hits: 0")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    actual = report()
    print(actual, end="")
    if actual != Path(__file__).with_suffix(".txt").read_text():
        raise SystemExit("Report differs from examples/retrieval_eval.txt")
