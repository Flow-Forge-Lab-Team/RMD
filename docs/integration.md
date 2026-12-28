# Use RMD with an existing store

Start by replacing one function that orders search results. Keep the database, index, embedding calls, access checks and final presentation in the application. The ranking API has no database connection.

Run the [working example](../examples/existing_store.py) from the repository root with Python 3.11 or newer.

```sh
python -m examples.existing_store
python -m unittest discover -s tests
```

The example uses a tiny in-memory store. Its keyword search and fixed similarity scores are illustrations. A real application supplies scores for the current query.

## A request from search to display

1. **Select.** The host determines the caller's scope from its authenticated session. Filter both search paths before selecting candidates. Apply the same rules to any distinct texts used for term frequency. Exclude deleted, expired, superseded and unauthorized records.
2. **Rank.** Give each passage a stable ID, text and any existing scores. Include a timestamp for recency or set `recency=False`. Pass a confirmed name match only when the host has verified it. The ranker returns ordered IDs.
3. **Resolve.** Accept only IDs from the authorized snapshot. Before display, quotation or model input, check current access and the original revision in the host store. Discard missing or changed records. Use a transaction or an equivalent consistent read in production. Never reuse a revision for a different record, including after deletion.
4. **Act.** The caller owns source links, provider and budget choices, consent and action approval. A match alone cannot authorize an action.

## Roll out independently

Build a wheel from a reviewed commit. Pin the exact distribution version and the SHA-256 digest of that wheel in the application's dependency lock. Keep the artifact alongside the previous build. Avoid a dependency on a moving branch. The import is `rmd` and the distribution is `rmd-retrieval`.

Keep the existing ranker selected while evaluating the new one. Replay synthetic queries against the same eligible candidates in the same order. For a one-shot stream, use a bounded snapshot or repeatable read. Compare ordered IDs and report aggregate differences only. Examine known correct answers separately. Matching the old order measures compatibility, not quality.

Enable the new ranker in the host only once the application tests pass. To roll back, select the existing ranker and restore the previous pinned build. Both paths use the same authorization checks. If authorization is unavailable, return no evidence. A failed access check must never trigger a broader search. No data migration or re-embedding is required for this change.
