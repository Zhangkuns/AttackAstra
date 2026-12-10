#!/usr/bin/env bash
# Build every commit in a range in its own worktree.
#
# A green tip does not prove the commits under it are green. This is how the broken
# snapshot commit chain was found: three commits in the middle could not compile
# because a module declaration lived in a later commit.
#
# Usage:
#   harness/check_commits.sh                 # last 5 commits up to HEAD
#   harness/check_commits.sh <base>..HEAD
#   harness/check_commits.sh <sha> <sha> ...
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

commits=()
if [[ $# -eq 0 ]]; then
  mapfile -t commits < <(git rev-list --reverse -n 5 HEAD)
elif [[ $# -eq 1 && "$1" == *..* ]]; then
  mapfile -t commits < <(git rev-list --reverse "$1")
else
  commits=("$@")
fi

if [[ ${#commits[@]} -eq 0 ]]; then
  echo "no commits to check"
  exit 0
fi

tmp_root="$(mktemp -d)"
trap 'rm -rf "$tmp_root"' EXIT

failed=()
for sha in "${commits[@]}"; do
  short="$(git rev-parse --short "$sha")"
  subject="$(git log --format=%s -n 1 "$sha")"
  worktree="$tmp_root/$short"
  target="$tmp_root/target-$short"
  printf '\n== %s %s ==\n' "$short" "$subject"
  if ! git worktree add --detach "$worktree" "$sha" >/dev/null 2>&1; then
    printf '  FAIL  could not create worktree\n'
    failed+=("$short (worktree)")
    continue
  fi
  if ( cd "$worktree" && CARGO_TARGET_DIR="$target" cargo build --release --offline ) \
       >"$tmp_root/$short.log" 2>&1; then
    printf '  ok    builds\n'
  else
    printf '  FAIL  build failed; last lines:\n'
    grep -E '^(error|  -->)' "$tmp_root/$short.log" | head -6 | sed 's/^/        /'
    failed+=("$short (build)")
  fi
  git worktree remove --force "$worktree" >/dev/null 2>&1 || true
done

printf '\n'
if [[ ${#failed[@]} -ne 0 ]]; then
  printf 'FAILED: %s\n' "${failed[*]}"
  echo "Each of these commits cannot be built on its own, so no result may cite it."
  echo "Fix by folding the missing declaration into the commit that introduced it."
  exit 1
fi
echo "ALL COMMITS BUILD"
