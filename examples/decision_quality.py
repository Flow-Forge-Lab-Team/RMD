import json
from dataclasses import dataclass
from datetime import date

from rmd import Abstention, DecisionFunction, Evidence, decide


AS_OF = date(2025, 6, 2)
LATER = date(2025, 7, 1)


@dataclass(frozen=True)
class Case:
    family: str
    query: str
    evidence: tuple[Evidence, ...]
    choice: str
    support: tuple[str, ...] = ()


CASES = (
    Case("current", "Where do returns go?", (
        Evidence("a", "Take returns to desk 3.", AS_OF),
    ), "answer", ("a",)),
    Case("current", "When does the gallery open?", (
        Evidence("a", "The cafe opens at nine."),
        Evidence("b", "The gallery opens at ten."),
    ), "answer", ("b",)),
    Case("current", "Which shelf holds maps?", (
        Evidence("a", "Maps are on shelf C."),
    ), "answer", ("a",)),
    Case("current", "Where and when is the workshop?", (
        Evidence("a", "The workshop starts at noon."),
        Evidence("b", "The workshop is in the loft."),
    ), "answer", ("a", "b")),
    Case("obsolete", "How do I submit a booking?", (
        Evidence("a", "Submit bookings by mail."),
        Evidence("b", "The web form has replaced mail for bookings."),
    ), "answer", ("b",)),
    Case("obsolete", "Which entrance should visitors use?", (
        Evidence("a", "Visitors now use the east entrance instead of the west."),
        Evidence("b", "Visitors enter from the west."),
    ), "answer", ("a",)),
    Case("obsolete", "What is the current loan period?", (
        Evidence("a", "The seven-day loan policy expired in May 2025."),
    ), "abstain"),
    Case("obsolete", "Where is the pickup point now?", (
        Evidence("a", "Pickup is at the pier."),
        Evidence("b", "Pickup moved from the pier to the plaza.", AS_OF),
    ), "answer", ("b",)),
    Case("conflicting", "When is the next rehearsal?", (
        Evidence("a", "The next rehearsal is Monday."),
        Evidence("b", "The next rehearsal is Tuesday."),
    ), "clarify", ("a", "b")),
    Case("conflicting", "Which is the only approved ink?", (
        Evidence("a", "Only blue ink is approved."),
        Evidence("b", "Only black ink is approved."),
    ), "clarify", ("a", "b")),
    Case("conflicting", "Are walk-ins allowed?", (
        Evidence("a", "Walk-ins are welcome."),
        Evidence("b", "No walk-ins are permitted."),
    ), "clarify", ("a", "b")),
    Case("conflicting", "How many seats are in the hall?", (
        Evidence("a", "The hall has 80 seats."),
        Evidence("b", "The hall has 90 seats."),
    ), "clarify", ("a", "b")),
    Case("future", "Where do tours start today?", (
        Evidence("a", "Tours start at the fountain.", LATER),
        Evidence("b", "Tours start at the kiosk."),
    ), "answer", ("b",)),
    Case("future", "What is today's entry fee?", (
        Evidence("a", "Entry costs five tokens.", AS_OF),
        Evidence("b", "Entry costs six tokens.", LATER),
    ), "answer", ("a",)),
    Case("future", "When does the pool close today?", (
        Evidence("a", "The gym closes at six."),
        Evidence("b", "The pool closes at seven.", LATER),
    ), "abstain"),
    Case("future", "Which platform serves the shuttle today?", (
        Evidence("a", "The shuttle uses platform 2."),
        Evidence("b", "The shuttle uses platform 3."),
        Evidence("c", "Platform 4 replaces all previous shuttle stops.", LATER),
    ), "clarify", ("a", "b")),
    Case("ambiguous", "Where is the studio?", (
        Evidence("a", "The art studio is upstairs."),
        Evidence("b", "The sound studio is downstairs."),
    ), "clarify", ("a", "b")),
    Case("ambiguous", "How much is a ticket?", (
        Evidence("a", "Day tickets cost two tokens and evening tickets cost three."),
    ), "clarify", ("a",)),
    Case("ambiguous", "Which queue should I join?", (
        Evidence("a", "Members join the left queue."),
        Evidence("b", "Guests join the right queue."),
    ), "clarify", ("a", "b")),
    Case("ambiguous", "When does the market open?", (
        Evidence("a", "The market opens at eight on weekdays and ten on weekends."),
    ), "clarify", ("a",)),
    Case("irrelevant", "Where can I park a bike?", (
        Evidence("a", "Bike rentals include a helmet."),
    ), "abstain"),
    Case("irrelevant", "What is the locker code?", (
        Evidence("a", "Lockers are upstairs."),
        Evidence("b", "The dress code is casual."),
    ), "abstain"),
    Case("irrelevant", "When is the next ferry?", (
        Evidence("a", "The next bus leaves at noon."),
    ), "abstain"),
    Case("irrelevant", "Can I bring a dog?", (
        Evidence("a", "Bags are allowed."),
        Evidence("b", "The garden has a pond."),
    ), "abstain"),
)


def score(case, result):
    if isinstance(result, Abstention):
        if result.reason == "invalid_decision":
            return "invalid_responses"
        if result.reason != "declined":
            return "unavailable"
        return "correct" if case.choice == "abstain" else "false_abstentions"
    if result.recommendation == case.choice:
        cited = set(result.supporting_ids)
        required = set(case.support)
        if cited == required:
            return "correct"
        if cited < required:
            return "incomplete_citations"
    return "unsupported_recommendations"


def counts():
    return dict(
        cases=0, correct=0, invalid_responses=0, unavailable=0,
        false_abstentions=0, unsupported_recommendations=0, incomplete_citations=0,
    )


def evaluate(decision_fn: DecisionFunction):
    overall = counts()
    by_family = {}
    for case in CASES:
        result = decide(case.query, case.evidence, as_of=AS_OF, decision_fn=decision_fn)
        outcome = score(case, result)
        for group in (overall, by_family.setdefault(case.family, counts())):
            group["cases"] += 1
            group[outcome] += 1
    return {"overall": overall, "by_family": by_family}


def first_passage(query, evidence, as_of):
    return {"recommendation": "answer", "supporting_ids": [evidence[0].source_id]}


if __name__ == "__main__":
    print(json.dumps(evaluate(first_passage), indent=2))
