# RMD

**Retrieve, Match, Decide**

RMD searches an AI agent’s memory and offers optional advice on whether the evidence supports an answer. Use a [local SQLite index](docs/sqlite_index.md) or [your existing search system](docs/integration.md). It runs offline on Python 3.11 or newer with no runtime dependencies.

## Try it

From a checkout, run `python -m pip install .` in a virtual environment or run this example at the repository root.

```python
from rmd import Candidate, rank

records = [
    Candidate("guide", "How to replace a lamp", similarity=0.89),
    Candidate("part", "Bulb for fixture LX-20"),
    Candidate("manual", "Lighting maintenance", similarity=0.71),
]
assert rank("replacement for LX-20", records) == ["part", "guide", "manual"]
```

For `rank`, the caller supplies eligible candidates and any similarity scores. A positive similarity admits a semantic match. Keyword matches work without vectors. Higher keyword scores break ties. Use consistent timestamps, increasing with time, or pass `recency=False` to ignore them.

`rank` returns up to five source IDs, deduplicating exact passage text. Use a stable ID per passage. The best caller-confirmed `name_match=True` with matching terms gets first priority, followed by hyphenated reference numbers, semantic results and keyword matches. A missing number or uncommon term can replace one result when doing so preserves a confirmed name match and all numbers, reference codes and rare terms already represented. Ties keep input order.

By default RMD counts distinct candidate texts for rarity. To limit memory use on a large stream, pass `distinct_texts=` a separate iterable of unique, authorized texts. RMD reads it only when it needs term frequencies. The caller must filter both inputs before ranking and recheck access before resolving the returned IDs.

## Match with local vectors

Use `match` when your application already has embeddings. These synthetic vectors illustrate a paraphrase with no shared words.

```python
from rmd import Candidate, Embedding, match

query = Embedding("demo-v1", (1, 0))
rows = [
    (Candidate("guide", "Fix a bike"), Embedding("demo-v1", (3, 1))),
    (Candidate("parts", "Bicycle parts"), None),
]
assert match("repair bicycle", query, rows) == ["guide", "parts"]
```

Pair each eligible candidate with its embedding or `None`. Use a space label that identifies the model and version. Vectors must be nonempty, finite and nonzero. A blank label, invalid vector, or mismatch in space or dimension with the query raises `ValueError`.

`match` replaces each similarity with cosine similarity for this query. Cosines within four binary64 machine epsilons of zero count as zero to avoid promoting orthogonal vectors through rounding. If either embedding is `None`, that candidate gets zero similarity and remains eligible for keyword matching. Pass `None` for the query embedding to use keywords alone. The original candidates stay unchanged. The same ranking rules, `recency` and `distinct_texts` options apply.

## Tune semantic matches

A weak positive similarity can outrank a keyword hit. Set `min_similarity` on `rank`, `match` or `SQLiteIndex.search` to require a minimum score before recency is considered. The default is zero. A semantic match must have a positive score at or above the cutoff. Lower scores still qualify for keyword and reference matches.

Use a finite nonnegative cutoff in your own score units for `rank`. For cosine similarity in `match` and SQLite, use a value from zero to one. Compare candidate cutoffs on labelled queries for each embedding space. Check missed paraphrases as well as irrelevant matches.

```python
from rmd import Candidate, rank

rows = [Candidate("weak", "Chair", similarity=0.01), Candidate("exact", "Bike")]
assert rank("Bike", rows) == ["weak", "exact"]
assert rank("Bike", rows, min_similarity=0.2) == ["exact"]
```

## Decide with selected evidence

For optional advice, pass selected passages to [`decide`](docs/decision.md). A caller-supplied function can recommend answering or asking for clarification with supporting IDs. Without a function, RMD abstains.

Run the [offline upgrade check](docs/offline_quality.md) with `python3 -m examples.offline_quality` to compare retrieval and scripted decisions with expected results.

Run the tests with `python -m unittest discover -s tests`.

## Where this is headed

In March, a customer asks for paper invoices. In June, they switch to email. A colleague later asks, “How should we send the next bill?”

1. **Retrieve** finds both instructions. Keyword search catches exact references, and embeddings connect “bill” with “invoice.”
2. **Match** checks who the instructions apply to, when they take effect, and which instruction replaces the other. It ranks the June request first and retains its source.
3. **Decide** can suggest email and cite the June request. If the switch has no effective date and the two instructions conflict, it can flag the ambiguity for the caller.

The host application decides whether to act. RMD never sends an invoice.

## Design goals

- Keep keyword search useful when embeddings are unavailable.
- Filter by the caller’s authorized scope before ranking. Keep a reference to the source of each result.
- Make decision support optional. Applications should be able to use ranked results directly or supply their own decision model.
- Keep provider selection, permissions, retention rules and spending limits under the host application’s control.
- Evaluate retrieval quality and unsupported answers separately, using synthetic histories.

## Project boundaries

Each application owns its data. Sharing the library should never require sharing a memory store. The core should work without a hosted database or a required decision provider.

Please use invented examples in public issues. Keep private conversations, embeddings, credentials and customer records out of reports and fixtures.
