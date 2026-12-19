"""Reconcile PR status labels against live review + CI state.

Keeps three managed labels truthful so humans and the PR dashboard can see at a glance
who is waiting on whom:

  fixes-requested  -> a human review currently requests changes
  waiting-author   -> changes requested, or required CI is red
  ready-to-merge   -> approved, required CI green, not a draft, no outstanding changes

Only these three labels are ever added or removed; every other label is left alone. The
reconciler is idempotent and self-healing: a scheduled run clears stale labels (e.g. on a
PR that was fixed and re-approved, or merged). Bot checks are advisory and never counted.

Read-only by default (prints the plan). Pass --apply to write labels via gh.

Usage:
    python scripts/label_hygiene.py --repo mflux-community/mflux            # dry-run, all open
    python scripts/label_hygiene.py --pr 1033 --apply                       # one PR, write
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

MANAGED = {"fixes-requested", "waiting-author", "ready-to-merge"}
# Required check name -> workflow that produces it. A same-named entry from another producer
# (for example a third-party app or status) must not satisfy a required check.
REQUIRED_CHECK_WORKFLOWS = {
    "lint": "Tests and Lint",
    "tests": "Tests and Lint",
    "py311-smoke": "Tests and Lint",
    "release-note": "Release note",
    "extract": "ci-extract",
}
REQUIRED_CHECKS = set(REQUIRED_CHECK_WORKFLOWS)
READY_COLOR = "2da44e"


def gh(args: list[str]) -> object:
    """Run a gh query that returns JSON."""
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)}: {result.stderr.strip()}")
    return json.loads(result.stdout) if result.stdout.strip() else None


def gh_mutate(args: list[str]) -> None:
    """Run a gh mutation (pr edit, label create). These print a URL or nothing, not JSON,
    so check the exit status only — parsing stdout as JSON would raise and abort the run."""
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)}: {result.stderr.strip()}")


def check_ok(entry: dict) -> bool:
    if "conclusion" in entry or "status" in entry:
        return (entry.get("conclusion") or "").upper() in {"SUCCESS"}
    return (entry.get("state") or "").upper() == "SUCCESS"


def check_failed(entry: dict) -> bool:
    if "conclusion" in entry or "status" in entry:
        return (entry.get("conclusion") or "").upper() in {"FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ERROR"}
    return (entry.get("state") or "").upper() in {"FAILURE", "ERROR"}


def is_required_entry(entry: dict) -> bool:
    name = entry.get("name") or entry.get("context") or ""
    expected = REQUIRED_CHECK_WORKFLOWS.get(name)
    return expected is not None and entry.get("workflowName") == expected


def latest_required_entries(rollup: list[dict]) -> list[dict]:
    """Keep only the newest entry per required check. GitHub keeps every rerun in the
    rollup, so an old failure must not hide a newer success. Entries sort by start time;
    entries without a time keep their rollup order."""
    latest: dict[str, tuple[tuple[str, int], dict]] = {}
    for index, entry in enumerate(rollup):
        if not is_required_entry(entry):
            continue
        name = entry.get("name") or entry.get("context") or ""
        key = (entry.get("startedAt") or "", index)
        if name not in latest or key >= latest[name][0]:
            latest[name] = (key, entry)
    return [entry for _, entry in latest.values()]


def ci_state(rollup: list[dict]) -> str:
    relevant = latest_required_entries(rollup)
    if any(check_failed(e) for e in relevant):
        return "red"
    if relevant and {e.get("name") or e.get("context") for e in relevant} >= REQUIRED_CHECKS:
        if all(check_ok(e) for e in relevant):
            return "green"
    return "pending"


def human_review(pr: dict) -> str:
    """Review verdict from human reviewers only: CHANGES_REQUESTED, APPROVED or NONE.

    pr["humanReviews"] holds each human reviewer's latest APPROVED / CHANGES_REQUESTED /
    DISMISSED review (see fetch_human_reviews). Any change request wins over an approval."""
    states = {r.get("state") for r in pr.get("humanReviews") or []}
    if "CHANGES_REQUESTED" in states:
        return "CHANGES_REQUESTED"
    if "APPROVED" in states:
        return "APPROVED"
    return "NONE"


def fetch_human_reviews(repo: str, number: int) -> list[dict]:
    """Latest decisive review per human reviewer. The REST review `user.type` tells apart
    Bot accounts (CodeRabbit, Greptile), which `gh pr view --json latestReviews` does not.
    COMMENTED and PENDING reviews do not replace an earlier approval or change request."""
    reviews = gh(["api", "--paginate", "--slurp", f"repos/{repo}/pulls/{number}/reviews"]) or []
    latest: dict[str, dict] = {}
    for page in reviews:
        for review in page:
            user = review.get("user") or {}
            if user.get("type") == "Bot" or review.get("state") not in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
                continue
            latest[user.get("login", "")] = review
    return [
        {"login": login, "state": r["state"], "submittedAt": r.get("submitted_at") or ""} for login, r in latest.items()
    ]


def changes_addressed(reviews: list[dict], last_commit: str) -> bool:
    """True when every human change request is older than the newest commit: the author has
    pushed since, so the PR waits on the reviewer, not the author. GitHub keeps the request
    until the reviewer reviews again.

    Limit: this uses commit (committer) time, not push time, because GitHub's API gives no
    reliable push time. A commit with a backdated committer time can look older than it is."""
    requested = [r.get("submittedAt") or "" for r in reviews if r.get("state") == "CHANGES_REQUESTED"]
    return bool(requested) and bool(last_commit) and all(last_commit > when for when in requested)


def fetch_last_commit_date(repo: str, number: int) -> str:
    detail = gh(["pr", "view", str(number), "-R", repo, "--json", "commits"]) or {}
    return max((c.get("committedDate") or "" for c in detail.get("commits") or []), default="")


def desired_labels(pr: dict) -> set[str]:
    # Closed/merged PRs and drafts carry none of the managed labels.
    if pr.get("state", "OPEN") != "OPEN" or pr.get("isDraft"):
        return set()
    review = human_review(pr)
    changes = review == "CHANGES_REQUESTED" and not pr.get("changesAddressed")
    approved = review == "APPROVED"
    ci = ci_state(pr.get("statusCheckRollup") or [])
    want: set[str] = set()
    if changes:
        want |= {"fixes-requested", "waiting-author"}
    elif ci == "red":
        want.add("waiting-author")
    if approved and ci == "green" and not changes:
        want.add("ready-to-merge")
    return want


def ensure_ready_label(repo: str) -> None:
    existing = {lab["name"] for lab in gh(["label", "list", "-R", repo, "--limit", "200", "--json", "name"])}
    if "ready-to-merge" not in existing:
        gh_mutate(
            [
                "label",
                "create",
                "ready-to-merge",
                "-R",
                repo,
                "--color",
                READY_COLOR,
                "--description",
                "Approved and required CI green; ready for a maintainer to merge",
                "--force",
            ]
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="mflux-community/mflux")
    parser.add_argument("--pr", type=int, default=None, help="reconcile only this PR")
    parser.add_argument("--apply", action="store_true", help="write labels (default: dry-run)")
    args = parser.parse_args()

    fields = "number,title,state,labels,reviewDecision,isDraft,statusCheckRollup"
    if args.pr:
        prs = [gh(["pr", "view", str(args.pr), "-R", args.repo, "--json", fields])]
    else:
        prs = gh(["pr", "list", "-R", args.repo, "--state", "open", "--limit", "1000", "--json", fields]) or []
        # Also clear stale managed labels left on closed/merged PRs.
        seen = {p["number"] for p in prs}
        for label in sorted(MANAGED):
            closed = (
                gh(
                    [
                        "pr",
                        "list",
                        "-R",
                        args.repo,
                        "--state",
                        "closed",
                        "--label",
                        label,
                        "--limit",
                        "1000",
                        "--json",
                        fields,
                    ]
                )
                or []
            )
            for p in closed:
                if p["number"] not in seen:
                    seen.add(p["number"])
                    prs.append(p)

    if args.apply:
        ensure_ready_label(args.repo)

    changed = 0
    failed = 0
    for pr in prs:
        try:
            changed += reconcile(pr, args)
        except RuntimeError as exc:
            # One bad PR must not abort the sweep; skip it and keep going.
            failed += 1
            print(f"[error] #{pr.get('number')}: {exc}", file=sys.stderr)

    verb = "would change" if not args.apply else "changed"
    print(f"{verb} {changed} of {len(prs)} PR(s)" + (f"; {failed} failed" if failed else ""))
    return 1 if failed else 0


def reconcile(pr: dict, args: argparse.Namespace) -> int:
    """Reconcile one PR's managed labels. Return 1 if a change was planned or made, else 0."""
    if pr.get("state", "OPEN") == "OPEN" and not pr.get("isDraft"):
        reviews = fetch_human_reviews(args.repo, pr["number"])
        pr = {**pr, "humanReviews": reviews}
        if any(r["state"] == "CHANGES_REQUESTED" for r in reviews):
            last_commit = fetch_last_commit_date(args.repo, pr["number"])
            pr["changesAddressed"] = changes_addressed(reviews, last_commit)
    current = {lab["name"] for lab in pr.get("labels", [])} & MANAGED
    want = desired_labels(pr)
    add, remove = want - current, current - want
    if not add and not remove:
        return 0
    plan = f"#{pr['number']}: +{sorted(add) or '[]'} -{sorted(remove) or '[]'}"
    if not args.apply:
        print(f"[dry-run] {plan}")
        return 1
    cmd = ["pr", "edit", str(pr["number"]), "-R", args.repo]
    for label in sorted(add):
        cmd += ["--add-label", label]
    for label in sorted(remove):
        cmd += ["--remove-label", label]
    gh_mutate(cmd)
    print(f"[applied] {plan}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
