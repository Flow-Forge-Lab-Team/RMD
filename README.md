# RMD

**Retrieve, Match, Decide**

RMD is a Python project for searching an AI assistant’s memory and deciding when the results support an answer. Its goal is to work across chat models and run locally with SQLite.

**Status** · Design stage. This repository has no installable package yet.

## An example

In March, a customer asks for paper invoices. In June, they switch to email. A colleague later asks, “How should we send the next bill?”

1. **Retrieve** finds both instructions. Keyword search catches exact references, and embeddings connect “bill” with “invoice.”
2. **Match** checks who the instructions apply to, when they take effect, and which instruction replaces the other. It ranks the June request first and retains its source.
3. **Decide** can suggest email and cite the June request. If the switch has no effective date and the two instructions conflict, it can flag the ambiguity for the caller.

The host application decides whether to act. RMD never sends an invoice.

## Design goals

- Keep keyword search useful when embeddings are unavailable.
- Filter by the caller’s authorized scope before ranking. Keep a reference to the source of each result.
- Make decision support optional. Applications should be able to use ranked results directly or supply their own decision model.
- Keep provider selection, permissions, retention rules and spending limits under the host application’s control.
- Evaluate retrieval quality and unsupported answers separately, using synthetic histories.

## Project boundaries

Each application owns its data. Sharing the library should never require sharing a memory store. The core should work without a hosted database or a required decision provider.

Please use invented examples in public issues. Keep private conversations, embeddings, credentials and customer records out of reports and fixtures.
