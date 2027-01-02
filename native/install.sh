#!/bin/sh
set -eu

if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "rust" ]; }; then
    echo "Usage: $0 [rust]" >&2
    exit 2
fi

src=$(cd "$(dirname "$0")" && pwd)
bin="${PREFIX:-$HOME/.local}/bin"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/rmd-build.XXXXXXXX")
stage=
trap 'rm -rf "$tmp"; if [ -n "$stage" ]; then rm -f "$stage"; fi' EXIT

target=${CARGO_TARGET_DIR:-$tmp/target}
cargo build --manifest-path "$src/rust/Cargo.toml" --target-dir "$target" --release --locked
exe="$target/release/rmd-search"
[ "$("$exe" --backend)" = "rust" ]
mkdir -p "$bin"
if [ -d "$bin/rmd-search" ]; then
    echo "$bin/rmd-search is a directory" >&2
    exit 1
fi
stage=$(mktemp "$bin/.rmd-search.XXXXXXXX")
install -m 755 "$exe" "$stage"
mv -f "$stage" "$bin/rmd-search"
printf 'Installed %s (rust)\n' "$bin/rmd-search"
