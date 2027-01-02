import math
import operator
from collections.abc import Iterable
from dataclasses import dataclass, field

from .ranking import Candidate, Source, rank

_EPS = 4 * math.ulp(1.0)
_NUM_TYPES = {int, float}
_DOT = getattr(math, "sumprod", None) or (lambda a, b: math.fsum(map(operator.mul, a, b)))


def _scaled_unit(values: tuple[float, ...]):
    scale = max(map(abs, values))
    scaled = [x / scale for x in values]
    norm = math.hypot(*scaled)
    return (x / norm + 0.0 for x in scaled)


@dataclass(frozen=True, slots=True)
class Embedding:
    space: str = field(repr=False)
    values: tuple[float, ...] = field(repr=False)
    _unit_cache: tuple[float, ...] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.space, str) or not self.space.strip():
            raise ValueError("Embedding space must be nonempty")
        try:
            values = self.values if type(self.values) is tuple else tuple(self.values)
            valid = bool(values) and set(map(type, values)) <= _NUM_TYPES and all(map(math.isfinite, values))
        except (TypeError, OverflowError):
            raise ValueError("Invalid embedding values") from None
        if not valid or not any(values):
            raise ValueError("Embedding must be finite and have nonzero norm")
        object.__setattr__(self, "space", str.__str__(self.space))
        object.__setattr__(self, "values", values)

    def _unit(self) -> tuple[float, ...]:
        cached = self._unit_cache
        if cached is not None:
            return cached
        unit = tuple(_scaled_unit(self.values))
        object.__setattr__(self, "_unit_cache", unit)
        return unit


def _cosine(unit: tuple[float, ...], other) -> float:
    if len(unit) != len(other):
        raise ValueError("Embedding dimensions must match")
    dot = 1.0 if type(other) is tuple and unit == other else _DOT(unit, other)
    return max(-1.0, min(1.0, dot)) if abs(dot) > _EPS else 0.0


def _check_min_similarity(value: float) -> None:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Minimum cosine similarity must be between zero and one")


def match(
    query: str, query_embedding: Embedding | None,
    candidates: Iterable[tuple[Candidate[Source], Embedding | None]],
    *, recency: bool = True, min_similarity: float = 0, distinct_texts: Iterable[str] | None = None,
    required_reference: str | None = None, min_lexical_coverage: float = 0,
) -> list[Source]:
    _check_min_similarity(min_similarity)
    unit = query_embedding._unit() if query_embedding is not None else ()

    def scored():
        for item, embedding in candidates:
            sim = 0.0
            if query_embedding is not None and embedding is not None:
                if query_embedding.space != embedding.space:
                    raise ValueError("Embedding spaces must match")
                sim = _cosine(unit, embedding._unit())
            yield Candidate(
                item.source_id, item.text, item.timestamp, sim, item.keyword_score, item.name_match
            )

    return rank(
        query, scored(), recency=recency, min_similarity=min_similarity,
        distinct_texts=distinct_texts, required_reference=required_reference,
        min_lexical_coverage=min_lexical_coverage,
    )
