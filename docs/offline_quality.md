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
To score another local decision function against the same labels, run this
from the checkout with your function bound to `my_decision`.

```python
from examples.offline_quality import evaluate_decisions

print(evaluate_decisions(my_decision))
```
