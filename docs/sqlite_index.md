# Search a local SQLite index

Run the [offline example](../examples/sqlite_index.py) from the repository root with
`python3 -m examples.sqlite_index`. It uses synthetic vectors and a temporary database.

Open a dedicated database with `with SQLiteIndex(path) as index:`. Each write
commits independently. Leaving the block closes the connection. Keep the file
private because it contains passage text and vectors. Before opening an older
file, read the [one-way upgrade instructions](#upgrade-an-existing-index).

To opt into [native Rust search](../native/README.md), use
`SQLiteIndex(path, search_binary="rmd-search")` with the installed command on
PATH. The default remains Python. Both options use the same database and write API.

- `put(collection, source_id, text, *, timestamp=0, status="active", embedding=None, expected_revision=None)`
  returns a new integer revision. Use nonblank string keys and consistent finite
  timestamps increasing with time. Each write replaces the entire passage,
  including its status and optional vector. Omitting the vector clears it.
- `put_many(collection, records)` inserts or replaces an iterable of
  `(source_id, text[, timestamp[, status[, embedding]]])` tuples in a single
  atomic SQLite transaction and returns the new revisions only after commit.
  Duplicate source IDs in one call keep the last record (earlier returned
  revisions are immediately superseded). Use it for bulk indexing instead of
  per-row commits.
- `remove(collection, source_id, *, expected_revision=None)` deletes that passage if present.
- `search(collection, query, *, query_embedding=None, eligible_ids=None, recency=True, min_similarity=0, required_reference=None, min_lexical_coverage=0)`
  returns up to five immutable `Hit` objects with `collection`, `source_id`,
  `revision`, `text` and `timestamp`. Ties follow revision order, oldest first.
- `is_current(hit)` checks whether that revision is still active in the same
  database. Replacement, removal and reinsertion invalidate earlier hits.

Use [required_reference](../README.md#require-an-exact-reference) for literal identifier lookups.
Set [min_lexical_coverage](../README.md#tune-keyword-matches) to limit partial keyword matches.
Search selects active rows in the exact collection. Keyword-only searches use
`json_each` up to 2,048 eligible IDs and SQLite FTS5 for larger or unrestricted
scopes; SQLite must be built with FTS5 and JSON support, and databases must use
UTF-8 encoding. Vector searches use the collection and source ID index via
`json_each` up to 16,384 eligible IDs; larger selections and unrestricted
vector searches scan active rows in revision order using the partial
active-revision index and filter before ranking. Only eligible IDs reach ranking,
including its rarity calculation. Pass an iterable of source IDs.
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

## Correct or remove a specific revision

When acting on a previously read passage, pass its revision to `put` or
`remove`. SQLite holds a write lock from the revision check through the
change. A missing record or a different revision raises `rmd.RevisionConflict`
and leaves the index unchanged. Reload the authoritative source and recheck
permissions before deciding whether to retry. Revisions belong to one
database and include inactive passages. An embedding update alone does
not change a passage revision.

Omitting `expected_revision` or passing `None` allows unconditional writes.
An earlier `is_current` check cannot protect against a later concurrent
change. The [workshop example](../examples/sqlite_index.py) uses conditional
writes for both correction and removal.

## Embed approved revisions

Pass an explicit mapping of eligible source IDs to revisions from `put` or
`Hit` in the same database and collection. Approve each revision for disclosure
before calling `embed`. Search access alone may be insufficient.

```python
from rmd import Embedding, SQLiteIndex

def synthetic(texts):
    return {key: Embedding("demo-v1", (1, 0)) for key in texts}

with SQLiteIndex(":memory:") as index:
    revision = index.put("workshop", "guide", "Fix a bike")
    written = index.embed(
        "workshop",
        eligible={"guide": revision},
        space="demo-v1",
        callback=synthetic,
        batch_size=8,
    )
    assert written == 1
```

The callback receives a dictionary mapping integer revisions to passage text.
Return a mapping with exactly those revision keys and one valid `Embedding`
in the requested space per key. The batch size limits records per call
(default 32). Limit the selection to cap total work. Empty selections,
missing or inactive rows, stale revisions and rows already embedded in the
requested space generate no work. A replacement needs fresh approval even
if the text is identical.

Each callback runs outside a database transaction. A successful batch
replaces the previous vectors without changing passage revisions. RMD skips
writes if the passage was replaced, deleted or embedded by another call in
the meantime. The return value counts vectors saved.

Raise an exception to refuse a batch or report an outage. Callback failures
propagate and invalid responses raise `ValueError`. The failed batch writes
nothing and earlier batches remain committed. Use `index.search("workshop",
"bike", eligible_ids={"guide"})` for keyword fallback. When ready, recheck
permissions and call `embed` again with the approved revisions. The caller
controls provider choice, timeouts, retry policy and cost. RMD schedules no
retries and cannot retract text already sent to a callback.

## Upgrade an existing index

Opening a dedicated RMD file upgrades it to format 3 automatically. **The
upgrade is one-way.** Stop all readers and writers, close their connections,
take a consistent backup and test the upgrade on a copy. Allow disk space
for SQLite's transaction journal. Upgrade all processes before resuming
access. To roll back, [restore the matching backup and previous build](integration.md#upgrade-and-roll-back).

The first open takes a write lock, converts any legacy JSON embeddings to
little-endian float64 unit vectors in batches of 64 rows, builds the FTS5
keyword index and partial active index, and advances `PRAGMA user_version = 3`
atomically. This uses stored data and requires no model calls. Building the
FTS5 index increases database file size (roughly 2–3× for text-only indexes).
It preserves passage revisions and embedding versions, clears obsolete cache
values and keeps any existing binary vectors. Write through `SQLiteIndex`
rather than direct SQL so non-ASCII FTS entries stay folded. If conversion
fails, the changes roll back. Correct the source of the error before retrying.

Older readers and previously installed `rmd-search` binaries cannot read format 3
databases; rebuild the optional native binary with `sh native/install.sh` when
upgrading. SQLite triggers reject attempts to insert or update JSON vectors with
`sqlite3.IntegrityError`. They do not prevent vector-free writes or deletions.
Never mix client versions.

SQLite reuses freed pages internally. The file may keep its original size.
To return space to the filesystem, schedule an optional `VACUUM` on the
backed-up index during downtime with enough space for a temporary copy.

## Measure search time

Run `python3 -m examples.sqlite_search_time` from the checkout. The
[probe](../examples/sqlite_search_time.py) builds a temporary database with
5,000 passages sharing a synthetic 384-dimensional vector. It reports the
median of five searches for one eligible ID and for the full collection.
Indexing time is excluded. Compare the same script and Python build on the
same hardware. The full scan computes exact cosine similarity for every
eligible vector in the query space. Binary storage avoids JSON decoding
and repeated normalization. These timings do not measure retrieval quality.

### Scale and correctness

For distinct vectors, run the [scale benchmark](../examples/sqlite_scale.py)
from the checkout in a fresh process per size. The 100,000-row run can use
hundreds of megabytes of temporary storage and take several minutes. Set `TMPDIR`
to select the volume.

```sh
python3 -m examples.sqlite_scale --rows 1000
python3 -m examples.sqlite_scale --rows 10000 --batch --binary rmd-search
python3 -m examples.sqlite_scale --rows 100000
```

The benchmark inserts seeded 384-dimensional vectors and synthetic service
logs. Every hundred rows include a correction and a deletion followed by
reinsertion. It reopens the file before measuring a keyword lookup and
cosine searches over one ID, a tenth of the IDs and all active IDs.
The cosine query shares no words with the corpus. With recency disabled,
an independent dot product divided by the vector norms determines the
expected order. Every search checks the ordered IDs and collection.
A draft passage and a second collection act as excluded exact matches.

JSON results include write time in seconds (including commits, excluding
input generation and reference scoring), file size and process peak RSS
in bytes on Linux and macOS. RSS includes setup and reference data. Each
query repeats after one untimed warmup. The default 20 timed samples give
a median and nearest-rank p95 in milliseconds. Use `--samples` to change
the count, `--batch` to time `put_many` bulk writes, `--binary` to test an
installed `rmd-search` executable, and `--min-similarity` to test a cosine
threshold. Short runs are useful for smoke checks only. Compare identical
sizes, sample counts, hardware, Python and SQLite builds. Inspect ordered
IDs before interpreting latency differences. The workload measures warm
repeated searches, without concurrent writers or model inference.
