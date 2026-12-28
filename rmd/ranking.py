import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

Source = TypeVar("Source")
_TOKEN = re.compile(r"[^\W_]+(?:[./-][^\W_]+)*")
_REFERENCE = re.compile(r"\w+(?:[./-]\w+)*")
_SEP = re.compile(r"[./-]")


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


def _words(text: str) -> list[str]:
    plain = text.lower() if text.isascii() else "".join(
        c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c)
    )
    return _TOKEN.findall(plain)


def _expand(found: list[str]) -> set[str]:
    out = set(found)
    for token in found:
        if "-" in token or "." in token or "/" in token:
            out.update(_SEP.split(token))
    return out


def tokens(text: str) -> set[str]:
    return _expand(_words(text))


def _check_filters(reference: str | None, coverage: float) -> None:
    if type(coverage) not in (int, float) or not 0 <= coverage <= 1:
        raise ValueError("Minimum lexical coverage must be between zero and one")
    if reference is not None and (not isinstance(reference, str) or not _REFERENCE.fullmatch(reference)):
        raise ValueError("Expected a single complete reference")


def _offer(pool: dict, text: str, entry: tuple) -> None:
    current = pool.get(text)
    if current is None or entry[0] > current[0]:
        pool[text] = entry
        if len(pool) > 5:
            del pool[min(pool, key=lambda key: pool[key][0])]


def rank(
    query: str, candidates: Iterable[Candidate[Source]],
    *, recency: bool = True, min_similarity: float = 0, distinct_texts: Iterable[str] | None = None,
    required_reference: str | None = None, min_lexical_coverage: float = 0,
) -> list[Source]:
    if type(min_similarity) not in (int, float) or not 0 <= min_similarity < math.inf:
        raise ValueError("Minimum similarity must be finite and nonnegative")
    _check_filters(required_reference, min_lexical_coverage)
    words = _words(query)
    terms = _expand(words)
    required = set(words) if min_lexical_coverage else set()
    if required_reference is not None and required_reference in _REFERENCE.findall(query):
        required.clear()
    numeric_terms = {term for term in terms if any(map(str.isdigit, term))}
    code_terms = {term for term in numeric_terms if "-" in term}
    best_name: tuple[tuple, str, Source] | None = None
    codes, meaning, lexical, strongest = {}, {}, {}, {}
    observed: set[str] = set()

    for pos, item in enumerate(candidates):
        if required_reference is not None and required_reference not in _REFERENCE.findall(item.text):
            continue
        if distinct_texts is None and terms:
            observed.add(item.text)
        time_key = (item.timestamp,) if recency else ()
        if item.similarity > 0 and item.similarity >= min_similarity:
            band = (round(item.similarity, 2),) if recency else ()
            _offer(meaning, item.text, ((*band, *time_key, item.similarity, -pos), item.source_id))
        if not terms:
            continue
        passage = _words(item.text)
        if required and len(required.intersection(passage)) / len(required) < min_lexical_coverage:
            continue
        overlap = terms & _expand(passage)
        if not overlap:
            continue
        priority = (len(overlap & numeric_terms), len(overlap), *time_key, item.keyword_score, -pos)
        entry = (priority, item.source_id)
        _offer(lexical, item.text, entry)
        for term in overlap:
            if term not in strongest or priority > strongest[term][0]:
                strongest[term] = (priority, item.text, item.source_id)
        if item.name_match and (best_name is None or priority > best_name[0]):
            best_name = (priority, item.text, item.source_id)
        if overlap & code_terms:
            _offer(codes, item.text, entry)

    chosen: dict[str, Source] = {best_name[1]: best_name[2]} if best_name else {}
    protected = len(chosen)
    for pool in (codes, meaning, lexical):
        if pool is lexical and len(chosen) == 5:
            break
        for text, (_, source_id) in sorted(pool.items(), key=lambda e: e[1][0], reverse=True):
            if len(chosen) == 5:
                break
            chosen.setdefault(text, source_id)
    else:
        return list(chosen.values())

    coverage = {text: tokens(text) & terms for text in chosen}
    present = set().union(*coverage.values())
    missing = strongest.keys() - present
    if missing:
        needed = present | missing
        important = needed & numeric_terms
        if important != needed:
            counts: Counter[str] = Counter()
            size = 0
            for text in observed if distinct_texts is None else distinct_texts:
                if required_reference is not None and required_reference not in _REFERENCE.findall(text):
                    continue
                size += 1
                counts.update(tokens(text) & needed)
            important |= {term for term in needed if counts[term] <= max(5, size // 100)}
        wanted = important & missing
        if wanted:
            _, extra_text, extra_id = max((strongest[w] for w in wanted), key=lambda e: e[0])
            extra_tokens = tokens(extra_text)
            for victim in reversed(list(chosen)[protected:]):
                retained = extra_tokens.union(*(v for k, v in coverage.items() if k != victim))
                if (important & present) <= retained:
                    del chosen[victim]
                    chosen[extra_text] = extra_id
                    break
    return list(chosen.values())
