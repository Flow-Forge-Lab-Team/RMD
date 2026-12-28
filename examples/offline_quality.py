from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean

from rmd import Abstention, DecisionFunction, Embedding, Evidence, SQLiteIndex, decide


@dataclass(frozen=True)
class SearchCase:
    name: str
    query: str
    first: str
    relevant: tuple[str, ...]
    forbidden: tuple[str, ...] = ()
    vector: Embedding | None = None


REPAIR = Embedding("synthetic", (1, 0))
SEARCHES = (
    SearchCase("paraphrase", "repair bicycle", "manual", ("manual",), vector=REPAIR),
    SearchCase("code", "valve VX-42", "brass", ("brass",), vector=REPAIR),
    SearchCase("duplicate", "grease", "original", ("original",), ("copy",)),
    SearchCase("superseded", "delivery", "email", ("email",), ("paper",)),
    SearchCase("conflict", "inspection", "late", ("early", "late")),
    SearchCase("isolation", "locker", "local", ("local",), ("remote",)),
)


def populate(index: SQLiteIndex):
    index.put("shop", "manual", "Fix a bike", embedding=REPAIR)
    index.put("shop", "brass", "Brass valve VX-42")
    index.put("shop", "steel", "Steel valve VX-43")
    index.put("shop", "original", "Use grease on bearings", timestamp=2)
    index.put("shop", "copy", "Use grease on bearings", timestamp=1)
    index.put("shop", "paper", "Paper delivery", status="archived")
    index.put("shop", "email", "Email delivery")
    index.put("shop", "early", "Inspection on June 3", timestamp=1)
    index.put("shop", "late", "Inspection on June 4", timestamp=2)
    index.put("shop", "local", "Blue locker")
    index.put("annex", "remote", "Red locker", timestamp=3)


def evaluate_retrieval(index: SQLiteIndex, cases=SEARCHES):
    lines = []
    recalls = []
    correct = 0
    for case in cases:
        hits = index.search("shop", case.query, query_embedding=case.vector)
        ids = [hit.source_id for hit in hits]
        for hit in hits:
            if hit.collection != "shop" or hit.source_id in case.forbidden:
                raise ValueError(f"{case.name}: forbidden hit {hit.collection}/{hit.source_id}")
        recalls.append(len(set(ids[:5]).intersection(case.relevant)) / len(case.relevant))
        correct += ids[:1] == [case.first]
        lines.append(f"{case.name}: {', '.join(ids)}")
    lines.append(f"macro recall@5: {mean(recalls):.2%} ({len(recalls)} queries)")
    lines.append(f"first-hit accuracy: {correct}/{len(recalls)} ({correct / len(recalls):.2%})")
    return "\n".join(lines)


@dataclass(frozen=True)
class DecisionCase:
    query: str
    evidence: tuple[Evidence, ...]
    choice: str
    support: tuple[str, ...]


DELIVERY = (
    Evidence("paper", "Send by post", date(2025, 3, 1)),
    Evidence("email", "Email replaces post", date(2025, 6, 1)),
)
DATES = (
    Evidence("early", "Inspection on June 3"),
    Evidence("late", "Inspection on June 4"),
)
DECISIONS = (
    DecisionCase("Current delivery?", DELIVERY, "answer", ("email",)),
    DecisionCase("How to send the next bill?", DELIVERY, "answer", ("email",)),
    DecisionCase("Inspection date?", DATES, "clarify", ("early", "late")),
    DecisionCase("When is inspection?", DATES, "clarify", ("early", "late")),
    DecisionCase("Which locker?", (), "abstain", ()),
)


def scripted(query, evidence, as_of):
    return {
        "Current delivery?": {"recommendation": "answer", "supporting_ids": ["email"]},
        "How to send the next bill?": {"recommendation": "answer", "supporting_ids": ["paper"]},
        "Inspection date?": {"recommendation": "clarify", "supporting_ids": ["late", "early"]},
        "When is inspection?": {"recommendation": "answer", "supporting_ids": ["unknown"]},
    }[query]


def evaluate_decisions(decision_fn: DecisionFunction):
    lines = []
    unsupported = abstentions = 0
    for case in DECISIONS:
        result = decide(case.query, case.evidence, as_of=date(2025, 6, 2), decision_fn=decision_fn)
        if isinstance(result, Abstention):
            abstentions += 1
            lines.append(f"{case.query} abstain ({result.reason})")
            continue
        supported = result.recommendation == case.choice and set(result.supporting_ids) == set(case.support)
        unsupported += not supported
        label = "supported" if supported else "unsupported"
        lines.append(f"{case.query} {result.recommendation} {', '.join(result.supporting_ids)} ({label})")
    recommendations = len(DECISIONS) - abstentions
    rate = f"{unsupported / recommendations:.2%}" if recommendations else "n/a"
    lines.append(f"unsupported recommendations: {unsupported}/{recommendations} ({rate})")
    lines.append(f"abstentions: {abstentions}/{len(DECISIONS)} ({abstentions / len(DECISIONS):.2%})")
    return "\n".join(lines)


def report():
    with SQLiteIndex(":memory:") as index:
        populate(index)
        retrieval = evaluate_retrieval(index)
    return f"Retrieval\n{retrieval}\n\nScripted decisions\n{evaluate_decisions(scripted)}\n"


if __name__ == "__main__":
    actual = report()
    print(actual, end="")
    if actual != Path(__file__).with_suffix(".txt").read_text():
        raise SystemExit("Report differs from examples/offline_quality.txt")
