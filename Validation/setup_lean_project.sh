#!/usr/bin/env bash
# One-time setup of a Lean 4 + Mathlib project that the compilation check uses.
#
#   ./setup_lean_project.sh                 # latest Mathlib (master)
#   MATHLIB_REV=v4.24.0 ./setup_lean_project.sh   # pin a Mathlib tag/commit
#
# What it does (nothing here runs the analysis):
#   1. creates ./lean_env with a lakefile that requires Mathlib,
#   2. copies Mathlib's own `lean-toolchain` so Lean and Mathlib versions match
#      (elan downloads that Lean toolchain the first time it is needed),
#   3. fetches the pre-built Mathlib .olean cache (several GB, one time) so that
#      `import Mathlib` takes seconds instead of hours.
#
# Requires: elan/lake (https://github.com/leanprover/elan), curl, git, internet.
# The Mathlib revision used is recorded in the reports, because statements
# written against another revision can fail on renamed lemmas.
set -euo pipefail
cd "$(dirname "$0")"

REV="${MATHLIB_REV:-master}"
DIR="lean_env"

command -v lake >/dev/null || { echo "lake not found: install elan first (https://github.com/leanprover/elan)"; exit 1; }
command -v curl >/dev/null || { echo "curl not found"; exit 1; }

if [ -f "$DIR/lake-manifest.json" ]; then
  echo "$DIR already exists; to rebuild it from scratch delete the folder first."
else
  mkdir -p "$DIR"
  cat > "$DIR/lakefile.toml" <<EOF
name = "lp_env"
defaultTargets = []

[[require]]
name = "mathlib"
scope = "leanprover-community"
rev = "$REV"
EOF
  curl -sSfL "https://raw.githubusercontent.com/leanprover-community/mathlib4/$REV/lean-toolchain" \
       -o "$DIR/lean-toolchain"
  echo "Lean toolchain for Mathlib $REV: $(cat "$DIR/lean-toolchain")"
fi

cd "$DIR"
lake update
lake exe cache get
echo
echo "Done. Verify with:  python run_validation.py check-env"
