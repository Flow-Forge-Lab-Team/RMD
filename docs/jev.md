# Jev advice with a host transport

Pass `rmd.jev.jev_decision(transport)` as the `decision_fn` in [decide](decision.md). Pass `None` as the transport to disable it. Importing RMD and ranking require no Jev dependency or setup.

Run the [synthetic conflict example](../examples/jev_advice.py) from the checkout with `python3 -m examples.jev_advice`. Its local function returns fixed choices. Both dock instructions appear in the clarification recommendation.

## Transport contract

The host receives one dictionary per eligible decision. Its `state` contains the query, ISO `as_of` date and ranked evidence keyed by request-local aliases (`e1`, `e2`, …). Each passage contains text and an ISO `effective_from` date or null. Aliases hide source keys only. Review the full query and text for disclosure before calling.

The `questions` map contains one [Choice](https://docs.typesafe.ai/primitives/choice) per passage plus a global `recommendation`. Each has `type`, `instructions` and named `criteria`. The host selects the model, checks access, context size and allowance, supplies credentials, manages timeouts and retries, and extracts the decoded answers dictionary from the response. Raise on service errors, exhausted allowance or unusable responses. RMD returns `Abstention("unavailable")` without retrying.

For example, the transport can return this map for two passages.

```json
{
  "recommendation": {"type": "choice", "choice": "answer"},
  "e1": {"type": "choice", "choice": "omit"},
  "e2": {"type": "choice", "choice": "answer"}
}
```

Return exactly the requested question keys. Each passage must select the global choice (`answer` or `clarify`) or `omit`. At least one passage must agree. For `abstain`, every passage must select `omit`. Missing, extra, malformed or contradictory answers yield `invalid_decision`. RMD maps citations back in rank order. Never reuse answers across requests.

The host owns any confidence or probability checks. The adapter ignores additional answer metadata. Independent choices can disagree, and matching choices cannot prove a passage supports a claim. Review the citations. The adapter neither splits nor truncates evidence to fit model limits.
