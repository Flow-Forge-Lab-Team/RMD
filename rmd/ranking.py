import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

Source = TypeVar("Source")
_RESULT_COUNT = 5
_WORD = re.compile(r"[^\W_]+")
_COMPOUND = re.compile(r"[^\W_]+(?:[./-][^\W_]+)+")


@dataclass(frozen=True, slots=True)
class Candidate(Generic[Source]):
    source_id: Source
    text: str
    timestamp: float = 0
    similarity: float = 0
    keyword_score: float = 0
    name_match: bool = False

    def __post_init__(self):
        if not all(map(math.isfinite, (self.timestamp, self.similarity, self.keyword_score))):
            raise ValueError("Timestamps and scores must be finite")


def tokens(text: str) -> set[str]:
    decomposed = unicodedata.normalize("NFD", text.casefold())
    plain = "".join(filter(lambda char: not unicodedata.combining(char), decomposed))
    return set(_WORD.findall(plain)).union(_COMPOUND.findall(plain))


class _Pool(Generic[Source]):
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.entries: dict[str, tuple[tuple, Candidate[Source]]] = {}

    def offer(self, item: Candidate[Source], priority: tuple):
        current = self.entries.get(item.text)
        if current is not None and current[0] >= priority:
            return
        self.entries[item.text] = (priority, item)
        if len(self.entries) > self.capacity:
            weakest = min(self.entries, key=lambda key: self.entries[key][0])
            del self.entries[weakest]

    def ordered(self) -> list[Candidate[Source]]:
        return [item for _, item in sorted(self.entries.values(), key=lambda e: e[0], reverse=True)]


def _qualifying_terms(missing: set[str], corpus: Iterable[str]) -> set[str]:
    numeric = {term for term in missing if any(map(str.isdigit, term))}
    if numeric == missing:
        return numeric
    counts = Counter()
    size = 0
    for text in corpus:
        size += 1
        counts.update(tokens(text) & missing)
    threshold = max(5, size // 100)
    return numeric | {term for term in missing if counts[term] <= threshold}


def rank(
    query: str,
    candidates: Iterable[Candidate[Source]],
    *,
    recency: bool = True,
    min_similarity: float = 0,
    distinct_texts: Iterable[str] | None = None,
) -> list[Source]:
    if type(min_similarity) not in (int, float) or not 0 <= min_similarity < math.inf:
        raise ValueError("Minimum similarity must be finite and nonnegative")
    terms = tokens(query)
    names = _Pool[Source](1)
    codes = _Pool[Source](_RESULT_COUNT)
    meaning = _Pool[Source](_RESULT_COUNT)
    lexical = _Pool[Source](_RESULT_COUNT)
    strongest: dict[str, tuple[tuple, Candidate[Source]]] = {}
    observed: set[str] = set()

    for position, item in enumerate(candidates):
        if distinct_texts is None:
            observed.add(item.text)
        time_key = (item.timestamp,) if recency else ()
        if item.similarity > 0 and item.similarity >= min_similarity:
            band = (round(item.similarity, 2),) if recency else ()
            meaning.offer(item, (*band, *time_key, item.similarity, -position))
        overlap = terms & tokens(item.text)
        if not overlap:
            continue
        numeric = {term for term in overlap if any(map(str.isdigit, term))}
        priority = (len(numeric), len(overlap), *time_key, item.keyword_score, -position)
        lexical.offer(item, priority)
        for term in overlap:
            if term not in strongest or priority > strongest[term][0]:
                strongest[term] = (priority, item)
        if item.name_match:
            names.offer(item, priority)
        if any("-" in term for term in numeric):
            codes.offer(item, priority)

    chosen: dict[str, Source] = {}
    for item in names.ordered():
        chosen[item.text] = item.source_id
    protected = len(chosen)
    for item in codes.ordered():
        chosen.setdefault(item.text, item.source_id)
        if len(chosen) == _RESULT_COUNT:
            break
    for item in meaning.ordered():
        if len(chosen) == _RESULT_COUNT:
            break
        chosen.setdefault(item.text, item.source_id)
    if len(chosen) < _RESULT_COUNT:
        for item in lexical.ordered():
            chosen.setdefault(item.text, item.source_id)
            if len(chosen) == _RESULT_COUNT:
                break
        return list(chosen.values())

    coverage = {text: tokens(text) & terms for text in chosen}
    present = set().union(*coverage.values())
    missing = strongest.keys() - present
    if missing:
        corpus = observed if distinct_texts is None else distinct_texts
        important = _qualifying_terms(present | missing, corpus)
        wanted = important & missing
        if wanted:
            _, extra = max((strongest[word] for word in wanted), key=lambda entry: entry[0])
            for victim in reversed(list(chosen)[protected:]):
                retained = tokens(extra.text).union(*(v for k, v in coverage.items() if k != victim))
                if (important & present) <= retained:
                    del chosen[victim]
                    chosen[extra.text] = extra.source_id
                    break
    return list(chosen.values())
