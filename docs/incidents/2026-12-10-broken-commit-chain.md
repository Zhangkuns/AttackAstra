# Incident: intermediate commits did not build

**Date:** 2026-12-10
**Severity:** attribution loss across a commit chain

## What happened

The snapshot bridge was committed in stages. `src/legend/battle/summon/snap.rs` and
its `pub(in crate::legend) mod snap;` declaration ended up in different commits: the
implementation landed in the "snapshot/restore" commit, the declaration in a later
"wire the module" commit.

Result: three commits in the middle of the chain could not compile. A green tip hid
it, because only the final commit was ever built.

## Impact

Any result that named one of those intermediate commits could not be reproduced. The
chain had to be rewritten with `git rebase -i` (folding the declaration into the
commit that introduced the module) and every commit then verified with its own
worktree build.

## Fix

- a declaration, module registration, or generated file always ships in the same
  commit as the implementation it belongs to
- every commit is verified with a real build before moving on:
  `git worktree add --detach /tmp/v <sha>` then build in that worktree
- `harness/check_commits.sh` runs that loop over a commit range

## Lesson

A green tip does not prove the commits under it are green. Attribution requires each
commit to build on its own.
