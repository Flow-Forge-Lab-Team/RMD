import re

from examples.accuracy_corpus import CALIBRATION, EVALUATION
from examples.retrieval_eval import Scores, embed
from rmd import SQLiteIndex, tokens


def populate(index, corpus, embed=embed):
    for time, (key, text) in enumerate(corpus.passages.items()):
        index.put(corpus.collection, key, text, timestamp=time, embedding=embed(text))
    index.put(corpus.collection, "old", corpus.archived, status="archived",
              timestamp=100, embedding=embed(corpus.archived))
    index.put(corpus.collection, "private", corpus.restricted,
              timestamp=101, embedding=embed(corpus.restricted))


def evaluate(index, corpora, embed=embed, threshold=0.6, *, semantic_only=False,
             references=False, coverage=0, rerank=False):
    total = Scores()
    families = {}
    for corpus in corpora:
        scope = (*corpus.passages, "old")
        for family, query, relevant in corpus.cases:
            reference = re.search(r"\b[A-Z]+-[0-9]+\b", query) if references else None
            hits = index.search(
                corpus.collection, "" if semantic_only else query, eligible_ids=scope,
                query_embedding=embed(query), min_similarity=threshold,
                required_reference=reference[0] if reference else None, min_lexical_coverage=coverage,
            )
            for hit in hits:
                if (hit.collection != corpus.collection or hit.source_id not in corpus.passages
                        or hit.text != corpus.passages[hit.source_id]):
                    raise ValueError(f"{query}: forbidden hit {hit.collection}/{hit.source_id}")
            if rerank:
                terms = tokens(query)
                hits = sorted(hits, key=lambda hit: len(terms & tokens(hit.text)), reverse=True)
            ids = [hit.source_id for hit in hits]
            total.add(ids, relevant)
            families.setdefault(family, Scores()).add(ids, relevant)
    return total, families


def report(embed=embed, threshold=0.6, corpora=EVALUATION):
    with SQLiteIndex(":memory:") as index:
        for corpus in corpora:
            populate(index, corpus, embed)
        total, families = evaluate(index, corpora, embed, threshold)
    return (f"{len(corpora)} collections, {total.count + total.unanswerable} queries, "
            f"minimum similarity {threshold:g}\n" + summary(total, families))


def summary(total, families):
    lines = []
    for name, scores in [("overall", total), *families.items()]:
        if scores.count:
            lines.append(f"{name}: {scores.summary()}")
        if scores.unanswerable:
            lines.append(f"{name} false positives: {scores.false_positives}/{scores.unanswerable} "
                         f"({scores.false_positives / scores.unanswerable:.2%})")
    return "\n".join([*lines, "forbidden hits: 0"])


if __name__ == "__main__":
    print(report())
