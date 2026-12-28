import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from .ranking import Candidate, Source, rank


@dataclass(frozen=True, slots=True)
class Embedding:
    space: str = field(repr=False)
    values: tuple[float, ...] = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.space, str) or not self.space.strip():
            raise ValueError("Embedding space must be nonempty")
        try:
            values = tuple(self.values)
            valid = all(type(x) in (int, float) and math.isfinite(x) for x in values)
        except (TypeError, OverflowError):
            raise ValueError("Invalid embedding values") from None
        if not valid or not any(values):
            raise ValueError("Embedding must be finite and have nonzero norm")
        object.__setattr__(self, "values", values)

    def _unit(self) -> tuple[float, ...]:
        scale = max(map(abs, self.values))
        scaled = tuple(x / scale for x in self.values)
        norm = math.hypot(*scaled)
        return tuple(x / norm for x in scaled)


def match(
    query: str,
    query_embedding: Embedding | None,
    candidates: Iterable[tuple[Candidate[Source], Embedding | None]],
    *,
    recency: bool = True,
    min_similarity: float = 0,
    distinct_texts: Iterable[str] | None = None,
) -> list[Source]:
    if type(min_similarity) not in (int, float) or not 0 <= min_similarity <= 1:
        raise ValueError("Minimum cosine similarity must be between zero and one")
    unit = query_embedding._unit() if query_embedding is not None else ()

    def scored():
        for item, embedding in candidates:
            similarity = 0.0
            if query_embedding is not None and embedding is not None:
                if query_embedding.space != embedding.space:
                    raise ValueError("Embedding spaces must match")
                if len(unit) != len(embedding.values):
                    raise ValueError("Embedding dimensions must match")
                other = embedding._unit()
                dot = 1.0 if unit == other else math.fsum(a * b for a, b in zip(unit, other))
                if abs(dot) > 4 * math.ulp(1.0):
                    similarity = max(-1.0, min(1.0, dot))
            yield replace(item, similarity=similarity)

    return rank(
        query, scored(), recency=recency, min_similarity=min_similarity, distinct_texts=distinct_texts
    )
