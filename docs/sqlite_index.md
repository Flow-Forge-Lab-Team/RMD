# Search a local SQLite index

Run the [offline example](../examples/sqlite_index.py) from the repository root with
`python3 -m examples.sqlite_index`. It uses synthetic vectors and a temporary database.

Open a dedicated database with `with SQLiteIndex(path) as index:`. Each write
commits independently. Leaving the block closes the connection. Keep the file
private because it contains passage text and vectors.

- `put(collection, source_id, text, *, timestamp=0, status="active", embedding=None)`
  returns a new integer revision. Use nonblank string keys and consistent finite
  timestamps increasing with time. Each write replaces the entire passage,
  including its status and optional vector. Omitting the vector clears it.
- `remove(collection, source_id)` deletes that passage if present.
- `search(collection, query, *, query_embedding=None, eligible_ids=None, recency=True, min_similarity=0)`
  returns up to five immutable `Hit` objects with `collection`, `source_id`,
  `revision`, `text` and `timestamp`. Ties follow revision order, oldest first.
- `is_current(hit)` checks whether that revision is still active in the same
  database. Replacement, removal and reinsertion invalidate earlier hits.

Search scans active rows in the exact collection. Only eligible IDs reach
`match`, including its rarity calculation. Pass an iterable of source IDs.
An empty iterable allows nothing. A bare string raises `TypeError`. Omit the
restriction or use `None` only when the whole active collection is authorized.
If access lookup fails, return no evidence. Before using a hit, recheck current
permissions and call `is_current` on the original index. A hit is a snapshot
and still contains its text after deletion.

Use `Embedding` for both stored and query vectors. The first successful write
for a space fixes its dimension across the database, even after removal.
Use a new space label for a different model or dimension. Eligible vectors
in the query space must match the query dimension. Other spaces and missing
vectors participate through keywords alone. Without a query vector the whole
search uses keywords. RMD makes no provider calls.

The index stores text and vector together in `rmd_passages`. SQLite assigns
a fresh autoincrement revision on every replacement. A future background
embedding writer can condition its update on collection, source ID and the
revision it read, discarding the result if no row matches.
