# Integrate RMD

Use Python 3.11 or newer. From a reviewed checkout, install into your application's virtual environment with `python3 -m pip install .`. The distribution is `rmd-retrieval` and the import is `rmd`. The examples run from the checkout and are separate from the installed package.

## Start with a standalone index

Run `python3 -m examples.sqlite_index` for a [temporary workshop index](../examples/sqlite_index.py). To keep data between runs, give [SQLiteIndex](sqlite_index.md) a dedicated path in private application storage. Reopen that same file for reads. The application owns the source records, index, permissions, retention, backups and any copies of results.

1. Write each passage with a stable source ID. Save the revision returned by `put` alongside the source version and collection. A correction replaces the whole passage and clears an omitted vector. Use [conditional writes](sqlite_index.md#correct-or-remove-a-specific-revision) for corrections and removals based on an earlier read.
2. Approve specific IDs and revisions for embedding. Pass that mapping to `embed` with a local callback and a versioned space. Repeat calls skip unchanged vectors in that space. Reapprove corrections before embedding them. The host chooses providers and sets work and cost limits.
3. Derive the collection and `eligible_ids` from current permissions. An empty set allows nothing and `None` allows the whole active collection. If permissions are unavailable, stop. For keyword fallback omit only `query_embedding` and keep the same scope.
4. Before displaying text or building [decision evidence](decision.md), recheck permission for that use, the authoritative source version and `is_current(hit)` on the original index. Drop stale or revoked hits. The index checks revision and active status only. The host decides whether to act on advice.
5. Call `remove` when retiring a passage. Treat this as logical deletion. Previously returned hits retain text, and database files, journals and backups may retain data. Apply the host's retention policy to each copy.

Keyword-only searches use indexed lookups up to 2,048 eligible IDs and FTS5 for larger or unrestricted scopes. Vector searches use indexed lookups up to 16,384 eligible IDs and scan active rows for larger or unrestricted [selections](sqlite_index.md). The five-hit result limit does not bound a vector scan. Embedding batch size limits callback inputs per call, so bound total work by limiting approved revisions. Measure latency and memory on representative collection sizes. For larger searches, use the [existing-store path](#use-rmd-with-an-existing-store) to shortlist eligible passages first.

## Upgrade and roll back

Build a wheel from a reviewed commit with `python3 -m pip wheel --no-deps .`. Pin its exact version and SHA-256 digest in the application lock and retain the previous wheel and lock. Run the [offline checks](offline_quality.md) and application tests before switching versions.

Opening an older SQLite index performs a [one-way format 3 upgrade](sqlite_index.md#upgrade-an-existing-index) (converting legacy JSON vectors to binary and building the FTS5 keyword index, which increases file size). Upgrade every reader, writer and optional `rmd-search` binary together. Pause writes, close connections and take a consistent backup before opening it with a new build. Test the upgrade on a copy. To roll back, close the new index, restore the previous build and matching backup, then replay subsequent changes and deletions from the source before serving searches. Recheck permissions and discard cached hits from the replaced database.

## Use RMD with an existing store

Start by replacing one function that orders search results. Keep the database, index, embedding calls, access checks and final presentation in the application. The ranking API has no database connection.

Run the [working example](../examples/existing_store.py) from the repository root with Python 3.11 or newer.

```sh
python -m examples.existing_store
python -m unittest discover -s tests
```

The example uses a tiny in-memory store. Its keyword search and fixed similarity scores are illustrations. A real application supplies scores for the current query.

### A request from search to display

1. **Select.** The host determines the caller's scope from its authenticated session. Filter both search paths before selecting candidates. Apply the same rules to any distinct texts used for term frequency. Exclude deleted, expired, superseded and unauthorized records.
2. **Rank.** Give each passage a stable ID, text and any existing scores. Include a timestamp for recency or set `recency=False`. Pass a confirmed name match only when the host has verified it. The ranker returns ordered IDs.
3. **Resolve.** Accept only IDs from the authorized snapshot. Before display, quotation or model input, check current access and the original revision in the host store. Discard missing or changed records. Use a transaction or an equivalent consistent read in production. Never reuse a revision for a different record, including after deletion.
4. **Act.** The caller owns source links, provider and budget choices, consent and action approval. A match alone cannot authorize an action.

### Roll out an existing-store ranker

Keep the existing ranker selected while evaluating the new one. Replay synthetic queries against the same eligible candidates in the same order. For a one-shot stream, use a bounded snapshot or repeatable read. Compare ordered IDs and report aggregate differences only. Examine known correct answers separately. Matching the old order measures compatibility, not quality.

Enable the new ranker in the host only once the application tests pass. To roll back, select the existing ranker and restore the previous pinned build. Both paths use the same authorization checks. If authorization is unavailable, return no evidence. A failed access check must never trigger a broader search. No data migration or re-embedding is required for this change.
