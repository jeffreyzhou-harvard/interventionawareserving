#!/usr/bin/env bash
# Show (and optionally apply) upstream KVFlow changes since the commit pinned in engine/UPSTREAM.md.
#   scripts/sync_upstream.sh          # fetch + print diffstat
#   scripts/sync_upstream.sh --apply  # git apply --3way --directory=engine/kvflow
set -euo pipefail
cd "$(dirname "$0")/.."
PINNED=$(grep -oE '`[0-9a-f]{40}`' engine/UPSTREAM.md | head -1 | tr -d '`')
UPSTREAM=${UPSTREAM:-https://github.com/PanZaifeng/KVFlow.git}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git clone --quiet "$UPSTREAM" "$TMP/kvflow"
HEAD=$(git -C "$TMP/kvflow" rev-parse HEAD)
echo "pinned:   $PINNED"
echo "upstream: $HEAD"
if [[ "$PINNED" == "$HEAD" ]]; then
  echo "engine is up to date"; exit 0
fi
git -C "$TMP/kvflow" diff --stat "$PINNED" "$HEAD"
if [[ "${1:-}" == "--apply" ]]; then
  git -C "$TMP/kvflow" diff --binary "$PINNED" "$HEAD" > "$TMP/upstream.patch"
  git apply --3way --directory=engine/kvflow "$TMP/upstream.patch"
  echo "applied. Now update the pinned commit in engine/UPSTREAM.md to $HEAD, re-run pytest, and review conflicts (git status)."
fi
