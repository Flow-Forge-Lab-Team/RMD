from collections.abc import Callable
from datetime import date

from .decision import DecisionFunction, Evidence


def _choice(instructions: str, **criteria: str) -> dict:
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def jev_decision(transport: Callable[[dict], object] | None) -> DecisionFunction | None:
    if transport is None:
        return None

    def advise(query: str, evidence: tuple[Evidence, ...], as_of: date) -> dict | None:
        aliases = {f"e{i}": item for i, item in enumerate(evidence, 1)}
        state = {
            "query": query,
            "as_of": as_of.isoformat(),
            "evidence": {
                k: {"text": p.text, "effective_from": p.effective_from.isoformat() if p.effective_from else None}
                for k, p in aliases.items()
            },
        }
        questions = {
            "recommendation": _choice(
                "How well does the evidence resolve the query on the supplied date?",
                answer="The evidence supports a clear answer.",
                clarify="The evidence reveals a specific ambiguity or conflict.",
                abstain="The evidence is irrelevant, insufficient or too uncertain.",
            ),
            **{
                alias: _choice(
                    f"Given all evidence, what does evidence.{alias} establish for the query?",
                    answer="This passage supports a clear answer with no unresolved conflict.",
                    clarify="This passage shows an ambiguity or participates in a conflict.",
                    omit="This passage supports neither conclusion.",
                )
                for alias in aliases
            },
        }
        answers = transport({"state": state, "questions": questions})
        if type(answers) is not dict or answers.keys() != {"recommendation", *aliases}:
            return None
        if any(
            type(a) is not dict or a.get("type") != "choice" or type(a.get("choice")) is not str
            for a in answers.values()
        ):
            return None
        rec = answers["recommendation"]["choice"]
        if rec not in ("answer", "clarify", "abstain"):
            return None
        citations = []
        for alias, item in aliases.items():
            choice = answers[alias]["choice"]
            if choice == "omit":
                continue
            if rec == "abstain" or choice != rec:
                return None
            citations.append(item.source_id)
        if rec == "abstain":
            return {"recommendation": "abstain"}
        return {"recommendation": rec, "supporting_ids": citations}

    return advise
