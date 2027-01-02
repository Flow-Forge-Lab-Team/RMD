# Optional decision support

After [checking access and revisions](integration.md), resolve the ranked IDs you want to share into `Evidence` in rank order. Use unique, nonblank string IDs and nonblank text. If your store uses other keys, map them to temporary strings for this request.

```python
from datetime import date
from rmd import Evidence, Recommendation, decide

selected = [
    Evidence("switch", "Send invoices by email.", date(2026, 6, 1)),
    Evidence("original", "Send invoices by post."),
]

def fixture(query, evidence, as_of):
    assert [item.source_id for item in evidence] == ["original"]
    return {"recommendation": "answer", "supporting_ids": ["original"]}

result = decide("How should invoices be delivered?", selected,
                as_of=date(2026, 5, 1), decision_fn=fixture)
assert result == Recommendation("answer", ("original",))
```

The host chooses the business date (`datetime.date`, not `datetime`). RMD excludes future passages before calling the function. An omitted effective date makes a passage immediately eligible. The host handles expiry and supersession. Ambiguous IDs, non-string text or blank text in eligible input raise `ValueError`.

## Callback contract

RMD calls `decision_fn(query, evidence, as_of)` once with a string, a tuple of frozen passages and a date. A host adapter can serialize these for its own transport, such as Jev, and return the decoded dictionary. Keep credentials, timeouts, consent and provider choices in the adapter. RMD supplies no transport.

| Callback result | Advice |
| --- | --- |
| `{"recommendation": "answer", "supporting_ids": ["original"]}` | Evidence supports answering. |
| `{"recommendation": "clarify", "supporting_ids": ["a", "b"]}` | Ask for clarification, for example when two applicable instructions conflict. |
| `{"recommendation": "abstain"}` | The function declines to advise. |

Both recommendations require a nonempty list of distinct IDs from the supplied tuple. Unknown IDs, extra fields (including generated answers or actions), other choices and malformed responses yield `Abstention("invalid_decision")`. An explicit abstention yields `Abstention("declined")`. An omitted function or callback exception yields `Abstention("unavailable")`. With a function but no eligible passages, RMD skips the call and returns `Abstention("no_evidence")`.

RMD checks citation membership. The function judges meaning and conflicts. Review the cited evidence before relying on advice. Only supply trusted callbacks because they run in your process. RMD has no store or action interface and leaves ranked results available on every abstention.

For Jev, see the [optional adapter and offline example](jev.md).
