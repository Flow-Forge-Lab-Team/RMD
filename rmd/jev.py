from collections.abc import Callable
from datetime import date

from .decision import DecisionFunction, Evidence


def _questions(aliases: dict[str, Evidence]) -> dict:
    questions = {
        "recommendation": {
            "type": "choice",
            "instructions": "How well does the evidence resolve the query on the supplied date?",
            "criteria": {
                "answer": "The evidence supports a clear answer.",
                "clarify": "The evidence reveals a specific ambiguity or conflict.",
                "abstain": "The evidence is irrelevant, insufficient or too uncertain.",
            },
        }
    }
    for alias in aliases:
        questions[alias] = {
            "type": "choice",
            "instructions": f"Given all evidence, what does evidence.{alias} establish for the query?",
            "criteria": {
                "answer": "This passage supports a clear answer with no unresolved conflict.",
                "clarify": "This passage shows an ambiguity or participates in a conflict.",
                "omit": "This passage supports neither conclusion.",
            },
        }
    return questions


def _decode(answers: object, aliases: dict[str, Evidence]) -> dict | None:
    if type(answers) is not dict or answers.keys() != {"recommendation", *aliases}:
        return None
    choices = {}
    for key, answer in answers.items():
        if type(answer) is not dict or answer.get("type") != "choice":
            return None
        choice = answer.get("choice")
        if type(choice) is not str:
            return None
        choices[key] = choice

    recommendation = choices.pop("recommendation")
    if recommendation not in ("answer", "clarify", "abstain"):
        return None
    citations = []
    for alias, passage in aliases.items():
        if choices[alias] == "omit":
            continue
        if recommendation == "abstain" or choices[alias] != recommendation:
            return None
        citations.append(passage.source_id)
    if recommendation == "abstain":
        return {"recommendation": "abstain"}
    return {"recommendation": recommendation, "supporting_ids": citations}


def jev_decision(transport: Callable[[dict], object] | None) -> DecisionFunction | None:
    if transport is None:
        return None

    def advise(query: str, evidence: tuple[Evidence, ...], as_of: date) -> dict | None:
        aliases = {f"e{i}": item for i, item in enumerate(evidence, 1)}
        state = {
            "query": query,
            "as_of": as_of.isoformat(),
            "evidence": {
                key: {
                    "text": item.text,
                    "effective_from": item.effective_from.isoformat() if item.effective_from else None,
                }
                for key, item in aliases.items()
            },
        }
        answers = transport({"state": state, "questions": _questions(aliases)})
        return _decode(answers, aliases)

    return advise
