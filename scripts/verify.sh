#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )); then
    echo 'Hosted workflows are forbidden' >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.prompt\.txt|\.events\.jsonl|\.last\.md|\.status|\.runner\.sh|[^/]*\.(DONE|log|dta)|(__pycache__|target)/.*|\.github/workflows/.*\.ya?ml)$'; then
    echo 'Runner files or workflows tracked' >&2
    exit 1
fi
git diff --check HEAD
unset PYTHONOPTIMIZE
export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS="$(getconf _NPROCESSORS_ONLN)"
cpu=-march=native
case "$(uname -m)" in arm64|aarch64) cpu=-mcpu=native ;; esac
export CLANG_FLAGS="-O3 $cpu -ffp-contract=off -pthread"
python_bin="${PYTHON:-/tmp/sota-venv/bin/python}"
if ! command -v "$python_bin" >/dev/null; then python_bin=python3; fi
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
clang $CLANG_FLAGS -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
"$python_bin" benchmarks/parity.py
"$python_bin" benchmarks/check.py
