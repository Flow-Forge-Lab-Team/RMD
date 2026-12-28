from datetime import date

from rmd import Evidence, Recommendation, decide
from rmd.jev import jev_decision


def offline_transport(request):
    assert set(request["questions"]) == {"recommendation", "e1", "e2"}
    return {
        "recommendation": {"type": "choice", "choice": "clarify"},
        "e1": {"type": "choice", "choice": "clarify"},
        "e2": {"type": "choice", "choice": "clarify"},
    }


if __name__ == "__main__":
    result = decide(
        "Where should returns go?",
        [Evidence("north", "Return to dock A."), Evidence("south", "Return to dock B.")],
        as_of=date(2026, 5, 1),
        decision_fn=jev_decision(offline_transport),
    )
    assert result == Recommendation("clarify", ("north", "south"))
    print(result)
