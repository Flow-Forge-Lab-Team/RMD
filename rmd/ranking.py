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


def _has_reference(text: str, reference: str) -> bool:
    return reference in text and reference in _REFERENCE.findall(text)


def _check_filters(reference: str | None, coverage: float) -> None:
    if type(coverage) not in (int, float) or not 0 <= coverage <= 1:
        raise ValueError("Minimum lexical coverage must be between zero and one")
    if reference is not None and (not isinstance(reference, str) or not _REFERENCE.fullmatch(reference)):
        raise ValueError("Expected a single complete reference")


def _offer(pool: list[tuple[tuple, str, Source]], prio: tuple, text: str, source_id: Source) -> None:
    if len(pool) == 5 and prio <= pool[-1][0]:
        return
    for i, (current, cur_text, _) in enumerate(pool):
        if cur_text == text:
            if prio <= current:
                return
            del pool[i]
            break
    entry = (prio, text, source_id)
    for i, (current, _, _) in enumerate(pool):
        if prio > current:
            pool.insert(i, entry)
            break
    else:
        pool.append(entry)
    if len(pool) > 5:
        pool.pop()


def _parse_query(query: str) -> tuple[list[str], set[str], tuple[tuple[str, tuple[str, ...]], ...]]:
    words = _words(query)
    simple: set[str] = set()
    code_compounds: dict[str, tuple[str, ...]] = {}
    for word in words:
        if ("-" in word or "." in word or "/" in word) and any(map(str.isdigit, word)):
            code_compounds.setdefault(word, tuple(_SEP.split(word)))
        elif "-" in word or "." in word or "/" in word:
            simple.add(word)
            simple.update(_SEP.split(word))
        else:
            simple.add(word)
    return words, simple, tuple(code_compounds.items())


def rank(
    query: str, candidates: Iterable[Candidate[Source]],
    *, recency: bool = True, min_similarity: float = 0, distinct_texts: Iterable[str] | None = None,
    required_reference: str | None = None, min_lexical_coverage: float = 0,
) -> list[Source]:
    if type(min_similarity) not in (int, float) or not 0 <= min_similarity < math.inf:
        raise ValueError("Minimum similarity must be finite and nonnegative")
    _check_filters(required_reference, min_lexical_coverage)
    words, simple, code_compounds = _parse_query(query)
    code_terms = {word for word, _ in code_compounds}
    terms = simple | code_terms
    required = set(words) if min_lexical_coverage else set()
    if required_reference is not None and _has_reference(query, required_reference):
        required.clear()
    numeric_terms = {term for term in terms if any(map(str.isdigit, term))}

    prefilter_search = None
    if terms and len(terms) <= 64 and all(term.isascii() for term in terms):
        needles = {t for t in simple if "-" not in t and "." not in t and "/" not in t}
        for _, parts in code_compounds:
            needles.add(max(parts, key=lambda part: (any(map(str.isdigit, part)), len(part))))
        prefilter_search = re.compile(
            r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, needles)) + r")(?![A-Za-z0-9])",
            re.IGNORECASE,
        ).search

    def matched_terms(text: str) -> tuple[list[str], set[str], set[str]]:
        if prefilter_search is not None and text.isascii() and prefilter_search(text) is None:
            return [], set(), set()
        passage = _words(text)
        expanded = _expand(passage)
        overlap = simple & expanded
        exact_codes: set[str] = set()
        for compound, parts in code_compounds:
            if compound in expanded:
                overlap.add(compound)
                exact_codes.add(compound)
            elif all(part in expanded for part in parts):
                overlap.add(compound)
        return passage, overlap, exact_codes

    best_name: tuple[tuple, str, Source] | None = None
    codes: list[tuple[tuple, str, Source]] = []
    meaning: list[tuple[tuple, str, Source]] = []
    lexical: list[tuple[tuple, str, Source]] = []
    strongest: dict[str, tuple[tuple, str, Source]] = {}
    observed: set[str] = set()
    track_observed = distinct_texts is None and bool(terms)
    has_terms = bool(terms)
    meaning_floor = 0.0

    for pos, item in enumerate(candidates):
        text = item.text
        if required_reference is not None and not _has_reference(text, required_reference):
            continue
        if track_observed:
            observed.add(text)
        time_val = item.timestamp if recency else 0.0
        if has_terms:
            passage, overlap, exact_set = matched_terms(text)
            exact_codes = len(exact_set)
            num_ov = len(overlap & numeric_terms) if overlap and numeric_terms else 0
            ov_len = len(overlap)
        else:
            passage, overlap, exact_codes, num_ov, ov_len = [], set(), 0, 0, 0

        sim = item.similarity
        if sim > 0 and sim >= min_similarity:
            sim_band = round(sim, 2) if recency else sim
            if sim_band >= meaning_floor:
                _offer(meaning, (sim_band, num_ov, exact_codes, ov_len, time_val, sim, -pos), text, item.source_id)
                if len(meaning) == 5:
                    meaning_floor = meaning[4][0][0]
        if not overlap:
            continue
        if required and len(required.intersection(passage)) / len(required) < min_lexical_coverage:
            continue
        sim_pos = sim if sim > 0 else 0.0
        sim_key = round(sim_pos, 2) if recency else sim_pos
        priority = (num_ov, exact_codes, ov_len, sim_key, time_val, item.keyword_score, -pos)
        _offer(lexical, priority, text, item.source_id)
        for term in overlap:
            if term not in strongest or priority > strongest[term][0]:
                strongest[term] = (priority, text, item.source_id)
        if item.name_match or exact_codes:
            recency_priority = (num_ov, exact_codes, ov_len, time_val, sim_key, item.keyword_score, -pos)
            if item.name_match and (best_name is None or recency_priority > best_name[0]):
                best_name = (recency_priority, text, item.source_id)
            if exact_codes:
                _offer(codes, recency_priority, text, item.source_id)

    chosen: dict[str, Source] = {best_name[1]: best_name[2]} if best_name else {}
    protected = len(chosen)
    for pool in (codes, meaning, lexical):
        if len(chosen) == 5:
            break
        for _, text, source_id in pool:
            if len(chosen) == 5:
                break
            chosen.setdefault(text, source_id)
    if len(chosen) < 5 or not strongest:
        return list(chosen.values())

    coverage = {text: matched_terms(text)[1:] for text in chosen}
    present = set().union(*(ov for ov, _ in coverage.values()))
    present_exact = set().union(*(ex for _, ex in coverage.values()))
    missing = strongest.keys() - present
    if missing:
        needed = present | missing
        important = needed & numeric_terms
        if important != needed:
            counts: Counter[str] = Counter()
            size = 0
            source_texts = observed if distinct_texts is None else distinct_texts
            check_ref = distinct_texts is not None and required_reference is not None
            for text in source_texts:
                if check_ref and not _has_reference(text, required_reference):
                    continue
                size += 1
                counts.update(matched_terms(text)[1] & needed)
            important |= {term for term in needed if counts[term] <= max(5, size // 100)}
        wanted = important & missing
        if wanted:
            _, extra_text, extra_id = max((strongest[w] for w in wanted), key=lambda e: e[0])
            extra_ov, extra_ex = matched_terms(extra_text)[1:]
            must_keep = important & present
            for victim in reversed(list(chosen)[protected:]):
                retained_ov = extra_ov.union(*(ov for k, (ov, _) in coverage.items() if k != victim))
                retained_ex = extra_ex.union(*(ex for k, (_, ex) in coverage.items() if k != victim))
                if must_keep <= retained_ov and present_exact <= retained_ex:
                    del chosen[victim]
                    chosen[extra_text] = extra_id
                    break
    return list(chosen.values())
