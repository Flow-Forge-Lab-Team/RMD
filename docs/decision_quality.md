# Offline decision quality

Run `python3 -m examples.decision_quality` from the checkout root with Python
3.11 or newer. The baseline always recommends answering with the first eligible
passage. It scores 5 correct, 18 unsupported and 1 incomplete out of 24.
It makes no model or network calls.

Pass a local [decision callback](decision.md) to the [evaluator](../examples/decision_quality.py)
to compare its JSON counts with the baseline.

```python
import json
from examples.decision_quality import evaluate, first_passage

print(json.dumps(evaluate(first_passage), indent=2))
```

Replace `first_passage` with your function accepting `(query, evidence, as_of)`.
Return a decoded decision dictionary. The callback controls any model settings
and transport. Keep those settings fixed when comparing runs.

## Cases

Each family has four fixed synthetic queries. Each call to `decide` uses June 2,
2025 and leaves one or two eligible passages for the callback. Only the evaluator
sees the labels. IDs are local to each query.

| Family | Expected decision |
| --- | --- |
| current | Answer with all passages needed to cover the question. |
| obsolete | Cite only the replacement, or abstain if only an expired rule remains. |
| conflicting | Clarify and cite both incompatible instructions. |
| future | Ignore July changes filtered by `decide`. Answer, clarify or abstain from the remaining evidence. |
| ambiguous | Clarify which interpretation applies and cite the alternatives. |
| irrelevant | Abstain because no passage supports a decision. |

Obsolete passages deliberately remain visible to test interpretation. In a
deployment the host handles expiry and supersession.

## Scoring

`overall` and each entry in `by_family` contain a `cases` total and mutually
exclusive counts. Divide each count by that group's cases for its share.

| Count | Rule |
| --- | --- |
| `correct` | Expected explicit abstention or expected recommendation with the exact required IDs in any order. |
| `invalid_responses` | Validation rejected the response, including an unknown ID or empty citation list. |
| `unavailable` | The callback failed or was unavailable. |
| `false_abstentions` | Explicit abstention when an answer or clarification was expected. |
| `incomplete_citations` | Correct recommendation with a nonempty strict subset of the required IDs. |
| `unsupported_recommendations` | Wrong recommendation, including recommending when abstention was expected, or any extra or incorrect eligible ID. |

These fixtures isolate decision behavior from retrieval. They do not assess
generated prose or estimate production accuracy.
