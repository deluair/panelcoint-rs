#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )); then
    echo 'Hosted workflows are forbidden' >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.prompt\.txt|\.events\.jsonl|\.last\.md|\.status|\.runner\.sh|\.run\.log|[^/]*\.DONE|\.github/workflows/.*\.ya?ml)$'; then
    echo 'Runner files or workflows tracked' >&2
    exit 1
fi
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
clang -O3 -ffp-contract=off benchmarks/reference.c -o target/reference
python3 benchmarks/parity.py
python3 benchmarks/check.py
