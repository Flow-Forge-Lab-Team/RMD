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


def _validate(result: object, eligible: set[str]) -> Recommendation | Abstention:
    invalid = Abstention("invalid_decision")
    if type(result) is not dict:
        return invalid
    choice = result.get("recommendation")
    if type(choice) is not str:
        return invalid
    if choice == "abstain" and result.keys() == {"recommendation"}:
        return Abstention("declined")
    if choice not in ("answer", "clarify") or result.keys() != {"recommendation", "supporting_ids"}:
        return invalid
    ids = result["supporting_ids"]
    if type(ids) is not list or not ids or len(ids) > len(eligible):
        return invalid
    if any(type(key) is not str or key not in eligible for key in ids):
        return invalid
    if len(set(ids)) != len(ids):
        return invalid
    return Recommendation(choice, tuple(ids))


def decide(
    query: str,
    evidence: Iterable[Evidence],
    *,
    as_of: date,
    decision_fn: DecisionFunction | None = None,
) -> Recommendation | Abstention:
    if decision_fn is None:
        return Abstention("unavailable")
    selected = []
    eligible = set()
    for item in evidence:
        if item.effective_from is not None and item.effective_from > as_of:
            continue
        if type(item.source_id) is not str or not item.source_id.strip() or item.source_id in eligible:
            raise ValueError("Evidence requires unique, nonblank string IDs")
        if not item.text.strip():
            raise ValueError("Evidence requires nonblank text")
        selected.append(item)
        eligible.add(item.source_id)
    if not selected:
        return Abstention("no_evidence")
    try:
        result = decision_fn(query, tuple(selected), as_of)
    except Exception:
        return Abstention("unavailable")
    return _validate(result, eligible)
