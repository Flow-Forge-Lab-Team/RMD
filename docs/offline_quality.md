# Offline upgrade check

Run from the checkout root with Python 3.11 or newer.

```sh
python3 -m examples.offline_quality
```

The command prints the [expected report](../examples/offline_quality.txt) on success.
It exits nonzero for any difference, including a change in ordering or abstention
reason. A forbidden ID or a hit from another collection fails immediately, even
after a correct first hit. Review individual rows before adopting a new baseline.

## Retrieval

Six queries share an in-memory SQLite index. A hand-built vector connects
“repair bicycle” to “Fix a bike” and competes with an exact valve code.
The other cases check duplicate suppression, an explicitly archived delivery
instruction, two conflicting inspection dates and a newer locker record in
another collection. The host marks the old instruction archived. The index
doesn't infer that it was replaced.

- Macro recall@5 averages the fraction of distinct relevant IDs found in the
  first five hits for each query. Finding only one inspection date earns half
  credit for that query. An empty result earns zero.
- First-hit accuracy counts queries with the expected ID in position one,
  divided by all queries. The newer inspection record should rank first even
  though both dates matter.

The expected scores are 100% and 6/6. These small fixtures check ranking
behavior and say little about real embedding quality.

## Decisions

The [evaluation module](../examples/offline_quality.py) passes fixed evidence
to [decide](decision.md) as of June 2, 2025. Retrieval changes cannot alter
these inputs. Both delivery instructions remain visible so a citation can be
valid yet support an obsolete instruction.

- Unsupported recommendations divide wrong choices or incorrect citation sets
  by all returned answer and clarify recommendations. Citation order is ignored.
  The script cites the old instruction once, giving 1/3. With no recommendations
  the rate is undefined and shown as n/a.
- Abstentions divide all abstentions by all five cases. An unknown ID is
  rejected and missing evidence bypasses the caller, giving 2/5.

The script deliberately makes errors to exercise validation and scoring.
These numbers measure neither provider quality nor the truth of generated prose.
To score another local decision function against the same labels, substitute
it for `scripted` in the following example.

```python
from examples.offline_quality import evaluate_decisions, scripted

print(evaluate_decisions(scripted))
```

## Labelled retrieval comparison

From the same checkout root, run the larger check and its tests offline.

```sh
python3 -m examples.retrieval_eval
python3 -m unittest discover -s tests
```

The command compares its output with the [expected report](../examples/retrieval_eval.txt)
and exits nonzero on drift. The [synthetic corpus](../examples/retrieval_corpus.py)
has 13 calibration queries in the depot and 38 queries held out from threshold calibration across the harbor
and summit. Each evaluation collection has 21 eligible passages, including
similar distractors and an identical pair. The newest copy represents the pair.
Each collection also has an archived instruction in scope and an active private
record outside scope. The two evaluation collections reuse IDs such as `route`
with different meanings. Every mode searches the same collection and ID list
for each query, independent of relevance. Any wrong collection, archived or
out-of-scope ID anywhere in the results fails immediately. Each hit must match
the expected text for its collection and ID. Repeated text also fails.

The [runner](../examples/retrieval_eval.py) uses in-memory SQLite with recency
enabled. Keyword search omits the query vector. Semantic-only search supplies
an empty keyword string and a vector. Hybrid supplies both. A fixed synonym
list folds some English terms before CRC32 maps tokens into 128 count bins.
Passages and queries use the same text-only transform. Collisions, partial
synonym coverage and hand-written examples limit what these scores mean.
They exercise retrieval behavior and cannot predict learned embedding quality.

Before loading evaluation records, the runner tries cosine floors from 0 to 1
in steps of 0.2 on semantic-only depot searches. It maximizes first-hit accuracy
minus the unanswerable false-positive rate, preferring the lowest floor on ties.
The selected floor of 0.60 applies to both vector modes. Keyword matches can
still pass independently.

| Mode | Macro recall@5 | First-hit accuracy | Unanswerable false positives | Forbidden hits |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 85.71% | 22/28 | 4/10 | 0 |
| Semantic-only | 82.14% | 21/28 | 0/10 | 0 |
| Hybrid | 100.00% | 24/28 | 4/10 | 0 |

The report also breaks down recall and first-hit accuracy by query family.
Both average over answerable queries only. Each query contributes its fraction
of distinct relevant IDs in the top five and earns first-hit credit for any
relevant ID at rank one. For unanswerable queries, any nonempty result counts
as one false positive, regardless of how many hits were returned.
