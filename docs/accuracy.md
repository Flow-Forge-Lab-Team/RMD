# Offline retrieval accuracy

From the checkout root, run with Python 3.11 or newer.

```sh
python3 -m examples.accuracy
python3 -m unittest discover -s tests
```

The CLI uses an in-memory SQLite index, the toy synonym embedding from
[retrieval_eval](../examples/retrieval_eval.py) and a fixed minimum cosine
similarity of 0.6. It needs no model downloads or additional packages.
It evaluates only the held-out split. The threshold is an example setting.

## Labels and scoring

[The generator](../examples/accuracy_corpus.py) builds 226 calibration queries
in two domains and 1,130 distinct evaluation queries in ten other domains.
The splits have separate collection names, passages, code prefixes and query
strings. Each collection has ten equipment types with east and west variants.
Local source IDs deliberately repeat across collections.

- First-hit accuracy counts a success when the first source ID is relevant.
  Macro recall@5 averages each query's fraction of distinct relevant IDs found
  in the first five results. Both use the 700 answerable evaluation queries.
  Requests covering both locations need both IDs for full recall.
- Any result for an unanswerable query counts as one false positive, even
  when several passages match. The denominator is 430 evaluation queries.
- Every returned hit must match the requested collection, an allowed active
  source ID and its expected text. A violation raises immediately, even after
  a correct first hit. The archived ID is in scope so status filtering matters.
  An active restricted ID is outside scope. Each collection also asks about
  an exact code stored in another collection in the same index.

The baseline scores 680/700 first hits (97.14%), 98.29% macro recall@5,
410/430 false positives (95.35%) and zero forbidden hits. Absent codes share
a prefix with local codes and foreign codes share a number. Missing attributes
share equipment terms. Keyword matches can still return local results below
the semantic threshold. A local match for a foreign code is a false positive.
Returning the foreign source itself would fail the run.

## Supplying embeddings

```python
from examples.accuracy import CALIBRATION, EVALUATION, evaluate, populate, report
from rmd import SQLiteIndex

def compare(embed, thresholds):
    with SQLiteIndex(":memory:") as index:
        for corpus in CALIBRATION:
            populate(index, corpus, embed)
        for threshold in thresholds:
            total, families = evaluate(index, CALIBRATION, embed, threshold)
            print(threshold, total.summary(), total.false_positives, total.unanswerable)
```

Pass a local callable mapping text to an `rmd.Embedding` with a consistent
space and dimension for passages and queries. Select settings on calibration
data, then call `print(report(embed, threshold, EVALUATION))` once with the
chosen threshold. Both splits are tuples of `examples.retrieval_corpus.Corpus`.
Each case is `(family, query, relevant_ids)`. Empty IDs mean unanswerable.
`evaluate` returns overall and per-family `examples.retrieval_eval.Scores`.

These short, templated maintenance records share vocabulary and structure
across splits. Queries for the same equipment are correlated. The toy vectors
use hand-written synonyms and may have hash collisions. The scores describe
this fixture and its mix of negatives. They cannot establish production
thresholds, real-world model quality or whether a downstream system would
answer correctly.
