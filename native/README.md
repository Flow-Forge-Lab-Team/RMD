# Install native Rust search

Build the optional [Rust](rust/main.rs) `rmd-search` executable from this checkout for read-only access to an RMD version 3 SQLite index. Rebuild it with `sh native/install.sh` when upgrading from a version 2 index. The executable runs without Python. The Python package remains available separately for indexing, upgrades, embedding and decision support.

## Build and install

Requires Rust with Cargo (tested with 1.101.0) and a C compiler; Cargo builds bundled SQLite with FTS5 and JSON support.

```sh
sh native/install.sh
```

By default this installs to `$HOME/.local/bin/rmd-search`. Set `PREFIX` to choose a different destination, for example `PREFIX="$VIRTUAL_ENV" sh native/install.sh` inside an activated virtual environment.

```sh
export PATH="$HOME/.local/bin:$PATH"
rmd-search --backend
```

For a Python-only setup, omit the native installation and the `search_binary` argument.

## Use the Python API

Install the Python package with `python3 -m pip install .` from the checkout. Pass a trusted executable path or a command on a trusted PATH.

```python
from rmd import SQLiteIndex

with SQLiteIndex("workshop.db", search_binary="rmd-search") as index:
    index.put("tools", "lamp", "Replace the lamp")
    hits = index.search("tools", "lamp", eligible_ids=["lamp"])
    assert [hit.source_id for hit in hits] == ["lamp"]
```

The first supported search starts a local process that reads the index through its own SQLite connection. Closing the index closes the process. Missing executables and unexpected failures raise errors. The default `SQLiteIndex(path)` continues to use only Python.

The Rust engine handles ASCII queries and passages (including punctuation, compound codes, `min_similarity`, `required_reference` and `min_lexical_coverage`), optional vectors, recency, eligible IDs, FTS5 keyword lookups, deduplication and rare-term replacement.

Python handles in-memory databases, open write transactions, non-ASCII queries or passages, queries with more than 64 distinct terms or parts, incompatible stored vectors and requests larger than 4 MiB. A fallback can require another scan. Both engines use compensated floating-point arithmetic, though extremely close score ties near rounding boundaries can still break differently across toolchains. Keep the [same permission checks](../docs/integration.md#start-with-a-standalone-index) with either engine.

## Use the command directly

With the example database above, send one JSON object per line. Each response is an array of up to five hits in rank order.

```sh
printf '%s\n' '{"collection":"tools","text":"lamp","recency":true,"eligible_ids":["lamp"]}' | rmd-search workshop.db
```

Supply `collection`, `text` and `recency`. Optional fields are `space` and `vector` (a nonempty finite nonzero array of the correct dimension), `eligible_ids` (`[]` allows nothing; omitting or `null` allows every active record in the collection), `min_similarity`, `required_reference` and `min_lexical_coverage`. Derive scope from current permissions, then recheck access and revision before using a hit.

A `null` response means the request needs the Python path, including for non-ASCII passages or an incompatible stored vector. Check exit status as well. Invalid requests can end the stream. Never retry by dropping eligibility or other filters.

## Verify the install

```sh
RMD_SEARCH="$(command -v rmd-search)" python3 -m unittest discover -s tests
```

This compares Rust results against Python across seeded queries, filters and standalone JSON requests, checks that search leaves the database unchanged and exercises restricted searches and updates. With no `RMD_SEARCH`, the suite skips tests that require a compiled executable.
