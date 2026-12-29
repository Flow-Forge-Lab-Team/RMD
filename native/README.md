# Install one native search engine

Choose **Rust** or **Blood** when installing from the checkout. Both build the same `rmd-search` command for read-only access to an existing RMD version 2 SQLite index. The executable runs without Python. The Python package remains available separately for indexing, upgrades, embedding and decision support.

## Build and switch

Run one command from the checkout. Both paths need a C compiler. These builds were tested on Apple silicon with macOS.

| Engine | Command | Build requirements |
| --- | --- | --- |
| [Rust](rust/main.rs) | `sh native/install.sh rust` | Rust with Cargo, tested with 1.101.0. Cargo builds bundled SQLite. |
| [Blood](blood/search.blood) | `sh native/install.sh blood` | Blood 0.0.26 and system SQLite headers and library. The [C adapter](blood/sql.c) provides SQLite and stream I/O. |

The installer builds only the chosen engine. By default it installs to `$HOME/.local/bin/rmd-search`. Set `PREFIX` to choose a different destination, for example `PREFIX="$VIRTUAL_ENV" sh native/install.sh rust` inside an activated virtual environment.

```sh
export PATH="$HOME/.local/bin:$PATH"
rmd-search --backend
```

To switch, run the other install command with the same prefix. The installer verifies the new executable before replacing the previous one. Reopen running clients to use the new engine. No database conversion is needed. For a Python-only setup, omit the native installation and the `search_binary` argument.

## Use the Python API

Install the Python package with `python3 -m pip install .` from the checkout. Pass a trusted executable path or a command on a trusted PATH. The same Python code works with either installation.

```python
from rmd import SQLiteIndex

with SQLiteIndex("workshop.db", search_binary="rmd-search") as index:
    index.put("tools", "lamp", "Replace the lamp")
    hits = index.search("tools", "lamp", eligible_ids=["lamp"])
    assert [hit.source_id for hit in hits] == ["lamp"]
```

The first supported search starts a local process that reads the index through its own SQLite connection. Closing the index closes the process. Missing executables and unexpected failures raise errors. The default `SQLiteIndex(path)` continues to use only Python.

The native engines handle ASCII passages and up to 64 distinct alphanumeric query terms separated by whitespace. They support optional vectors, recency, eligible IDs, deduplication and rare-term replacement. Extremely close cosine scores can rank differently due to floating-point rounding.

Python handles in-memory databases, open write transactions, non-ASCII passages, complex queries, required references, positive cutoffs and requests larger than 4 MiB. Blood also defers IDs or passages over 64 KiB to Python. A fallback can require another scan. Keep the [same permission checks](../docs/integration.md#start-with-a-standalone-index) with either engine.

## Use the command directly

With the example database above, send one JSON object per line. Each response is an array of up to five hits in rank order.

```sh
printf '%s\n' '{"collection":"tools","text":"lamp","recency":true,"eligible_ids":["lamp"]}' | rmd-search workshop.db
```

Supply `collection`, `text` and `recency`. For semantic search include both `space` and `vector`, a nonempty finite nonzero array of the correct dimension. An empty `eligible_ids` list allows nothing. Omitting the field or passing `null` allows every active record in the collection. Derive scope from current permissions, then recheck access and revision before using a hit.

A `null` response means the request needs the Python path, including for non-ASCII passages or an incompatible stored vector. Check exit status as well. Blood exits with status 3 if a field exceeds its buffer. Invalid requests can end the stream. Never retry by dropping eligibility or other filters.

## Verify the selected install

```sh
RMD_SEARCH="$(command -v rmd-search)" python3 -m unittest discover -s tests
```

This includes 80 seeded comparisons against Python, checks that search leaves the database unchanged and exercises restricted searches and updates. With no `RMD_SEARCH`, the suite skips tests that require a compiled executable.
