# RMD

**Retrieve, Match, Decide**

RMD searches an AI agent’s memory and offers optional advice on whether the evidence supports an answer. Use a [local SQLite index](docs/sqlite_index.md) or [your existing search system](docs/integration.md#use-rmd-with-an-existing-store). It runs offline on Python 3.11 or newer with no runtime dependencies.

## Quick start

From the repository root, run the [offline workshop example](examples/sqlite_index.py) with Python 3.11 or newer. No install, credentials or model download required.

```sh
python3 -m examples.sqlite_index
```

The example creates and reopens a temporary SQLite database. It embeds one approved revision locally and saves zero vectors on retry. Searching for “repair bicycle” finds parts by keyword. A synthetic query vector also finds “Fix a bike at bench 2”.

The application revokes access to the parts record before passing evidence to a scripted adviser. Correcting the guide to bench 3 invalidates the old hit. Removing the guide leaves an empty search. The temporary directory is cleaned up on exit.

## Optional native search

Build the optional Rust engine from this checkout with `sh native/install.sh`. Check the installed binary with `~/.local/bin/rmd-search --backend`.

See [native/README.md](native/README.md) for requirements, standalone JSON queries and using the binary with `SQLiteIndex`. The default Python installation needs no compiler.

## Choose an integration

- **Start locally** with the [SQLite API and embedding batches](docs/sqlite_index.md). See the [integration guide](docs/integration.md) for installation, access checks, scan costs and rollback.
- **Keep your search system** with the [existing-store example](docs/integration.md#use-rmd-with-an-existing-store). [Rank scored passages](#rank-scored-passages) or [match local vectors](#match-with-local-vectors) and [tune the cutoff](#tune-semantic-matches).
- **Evaluate results** with the [offline quality check](docs/offline_quality.md) and review the [optional decision API](docs/decision.md).

## Rank scored passages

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

`rank` returns up to five source IDs, deduplicating exact passage text. Use a stable ID per passage. The best caller-confirmed `name_match=True` with matching terms gets first priority, followed by exact compound reference codes (both prioritizing recency before similarity when recency is enabled), semantic results (with lexical overlap breaking ties inside a recency band) and keyword matches (retaining positive similarity below any cutoff). Alphanumeric compound query codes require either the exact compound or all of its parts to match. A missing number or uncommon term can replace one result when doing so preserves a confirmed name match and all numbers, exact reference codes and rare terms already represented. Ties keep input order.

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

## Require an exact reference

If the caller knows the identifier, pass `required_reference` to `rank`, `match` or `SQLiteIndex.search`. Only passages containing that complete, case-sensitive reference can rank, even with a strong embedding or name match. This filter does not add terms to the query or grant access. Leave it unset for ordinary searches.

A reference is one or more letters, digits or underscores with optional internal hyphens, dots or slashes separating groups. Leading zeros matter. For example, `BN-42` matches `(BN-42).` but excludes `BN-042`, `bn-42` and `BN-42/A`. Invalid references raise `ValueError`.

```python
from rmd import Candidate, rank

rows = [Candidate("bell", "BN-24 bell", similarity=1), Candidate("buoy", "BN-42 buoy")]
assert rank("BN-42", rows, required_reference="BN-42") == ["buoy"]
assert rank("BN-99", rows, required_reference="BN-99") == []
```

## Tune keyword matches

Pass `min_lexical_coverage` to `rank`, `match` or `SQLiteIndex.search` to exclude weak keyword matches. The default of zero keeps the usual keyword ranking. A positive value through 1 requires at least that fraction of distinct whole query terms in the passage. Case and accents are folded. A compound like `BN-42` counts once, and `BN-24` does not cover it.

```python
from rmd import Candidate, rank

rows = [Candidate("hours", "Ferry departure noon")]
assert rank("ferry ticket price", rows, min_lexical_coverage=0.5) == []
```

The cutoff also applies to name and rare-term matches. If the query itself includes the exact `required_reference`, that reference satisfies the lexical cutoff. Semantic matches remain independent of lexical coverage and still require the specified reference when one is set. Tune both cutoffs together. High coverage can lose paraphrases and longer questions, especially without embeddings.

## Tune semantic matches

A weak positive similarity can outrank a keyword hit. Set `min_similarity` on `rank`, `match` or `SQLiteIndex.search` to require a minimum score before recency is considered. The default is zero. A semantic match must have a positive score at or above the cutoff. Lower scores still qualify for keyword and reference matches.

Use a finite nonnegative cutoff in your own score units for `rank`. For cosine similarity in `match` and SQLite, use a value from zero to one. Compare candidate cutoffs on labelled queries for each embedding space. Check missed paraphrases as well as irrelevant matches.

```python
from rmd import Candidate, rank

rows = [Candidate("weak", "Chair", similarity=0.01), Candidate("exact", "Bike")]
assert rank("Bike", rows) == ["weak", "exact"]
assert rank("Bike", rows, min_similarity=0.2) == ["exact"]
```

Run `python3 -m examples.calibrate` to [compare hybrid settings](docs/accuracy.md#calibrate-hybrid-search) on separate synthetic domains. The example also measures the effects of requiring references and reranking the top five.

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
