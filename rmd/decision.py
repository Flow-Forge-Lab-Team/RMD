from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from typing import Literal


@dataclass(frozen=True, slots=True)
class Evidence:
    source_id: str
    text: str
    effective_from: date | None = None


@dataclass(frozen=True, slots=True)
class Recommendation:
    recommendation: Literal["answer", "clarify"]
    supporting_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Abstention:
    reason: Literal["no_evidence", "unavailable", "declined", "invalid_decision"]


DecisionFunction = Callable[[str, tuple[Evidence, ...], date], object]


def decide(
    query: str, evidence: Iterable[Evidence], *, as_of: date, decision_fn: DecisionFunction | None = None
) -> Recommendation | Abstention:
    if decision_fn is None:
        return Abstention("unavailable")
    if type(as_of) is not date:
        raise TypeError("as_of must be a date")
    selected: dict[str, Evidence] = {}
    for item in evidence:
        if item.effective_from is not None and item.effective_from > as_of:
            continue
        if type(item.source_id) is not str or not item.source_id.strip() or item.source_id in selected:
            raise ValueError("Evidence requires unique, nonblank string IDs")
        if type(item.text) is not str or not item.text.strip():
            raise ValueError("Evidence requires nonblank text")
        selected[item.source_id] = item
    if not selected:
        return Abstention("no_evidence")
    try:
        result = decision_fn(query, tuple(selected.values()), as_of)
    except Exception:
        return Abstention("unavailable")
    if type(result) is not dict or type(choice := result.get("recommendation")) is not str:
        return Abstention("invalid_decision")
    if choice == "abstain" and result.keys() == {"recommendation"}:
        return Abstention("declined")
    ids = result.get("supporting_ids")
    if (
        choice in ("answer", "clarify")
        and result.keys() == {"recommendation", "supporting_ids"}
        and type(ids) is list and 0 < len(ids) <= len(selected)
        and all(type(key) is str and key in selected for key in ids)
        and len(set(ids)) == len(ids)
    ):
        return Recommendation(choice, tuple(ids))
    return Abstention("invalid_decision")
