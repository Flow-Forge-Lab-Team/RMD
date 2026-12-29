#!/bin/sh
set -eu

case "${1:-}" in
    rust|blood) ;;
    *) echo "Usage: $0 rust|blood" >&2; exit 2 ;;
esac
[ "$#" -eq 1 ] || { echo "Choose one engine" >&2; exit 2; }

src=$(cd "$(dirname "$0")" && pwd)
bin="${PREFIX:-$HOME/.local}/bin"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/rmd-build.XXXXXXXX")
stage=
trap 'rm -rf "$tmp"; if [ -n "$stage" ]; then rm -f "$stage"; fi' EXIT
case "$1" in
    rust)
        target=${CARGO_TARGET_DIR:-$tmp/target}
        cargo build --manifest-path "$src/rust/Cargo.toml" --target-dir "$target" --release --locked
        exe="$target/release/rmd-search"
        ;;
    blood)
        (cd "$src/blood" && blood build blood_rmd --emit staticlib --release -o "$tmp/search.a")
        exe="$tmp/rmd-search"
        "${CC:-cc}" -O3 "$src/blood/sql.c" "$tmp/search.a" -lsqlite3 -lm -o "$exe"
        ;;
esac
[ "$("$exe" --backend)" = "$1" ]
mkdir -p "$bin"
if [ -d "$bin/rmd-search" ]; then
    echo "$bin/rmd-search is a directory" >&2
    exit 1
fi
stage=$(mktemp "$bin/.rmd-search.XXXXXXXX")
install -m 755 "$exe" "$stage"
mv -f "$stage" "$bin/rmd-search"
printf 'Installed %s (%s)\n' "$bin/rmd-search" "$1"
