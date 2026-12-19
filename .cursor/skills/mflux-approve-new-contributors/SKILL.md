---
name: mflux-approve-new-contributors
description: Approve pending CI workflow runs for first-time contributors' fork PRs so the required branch-protection checks can run. Use when a new contributor's CI is stuck in action_required, when the "New Contributors" discussion (#1048) alerts you, or when the maintainer asks to approve new contributors.
---
# Approve new-contributor CI runs

## When to Use

- The "New Contributors" discussion (#1048) posts an alert about a new fork PR.
- A first-time contributor's PR shows checks as pending / `action_required` and cannot merge.
- The maintainer asks to "approve new contributors" or "unblock the new contributor's CI".

## Why this is needed

`main` is branch-protected: `lint`, `tests`, `py311-smoke`, `release-note`, and `extract` must
pass, plus one human approval. Fork PRs from contributors **new to GitHub** do not run CI
until a maintainer approves the workflow runs (GitHub policy
`first_time_contributors_new_to_github`). Until then the required checks sit pending and the
PR cannot merge. Approving the runs is a maintainer action; this skill does it.

## Instructions

Run the justfile recipe. It approves only runs whose head SHA matches a currently open PR,
so stale snapshots from earlier pushes are left alone:

```sh
just approve-new-contributors
```

Report the printed summary: how many runs were approved, how many were skipped.

If `just` is unavailable, do it directly with `gh`:

```sh
set -euo pipefail
repo="mflux-community/mflux"
open_shas=$(gh pr list -R "$repo" --state open --limit 1000 --json headRefOid --jq '.[].headRefOid')
runs=$(gh run list -R "$repo" --status action_required --limit 1000 --json databaseId,headSha \
  --jq '.[] | "\(.databaseId) \(.headSha)"')
while read -r id sha; do
  [ -z "$id" ] && continue
  if [ -n "$open_shas" ] && echo "$open_shas" | grep -qFx "$sha"; then
    gh api "repos/$repo/actions/runs/$id/approve" -X POST && echo "approved $id"
  fi
done <<< "$runs"
```

## After approving

- The approved runs start. Watch them with `gh pr checks <n>` if the maintainer wants the result.
- Approval does **not** review the code. A human still owes the PR a review (1 approval required).
- If a run fails, that is a real CI signal — treat it like any other red check.

## Rules

- This is a write action on GitHub (it approves workflow runs). The maintainer invoking the
  skill has authorized it. Do not approve runs for PRs that are not open.
- Do not merge, review, or comment on the PR as part of this skill. Approve runs only.
- Never force-push or modify the contributor's branch.