"""Publish the generated PR dashboard to GitHub.

Writes the PNG to a single-commit orphan branch (default `pr-dashboard`) via the Git Data
API, then updates the body of the "PR Dashboard" discussion to embed the image plus
a markdown table fallback. GitHub's GraphQL API has no pin mutation, so a maintainer pins
the discussion once by hand in the web UI. This is the WRITE step; generate.py is read-only.

Used by the scheduled workflow and by `just pr-dashboard-publish`. Requires a token with
contents:write and discussions:write on the repo (the workflow's GITHUB_TOKEN has both).

Usage:
    python scripts/pr_dashboard/publish.py --repo mflux-community/mflux \
        --out DIR --discussion-id D_xxx
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def _run_gh(cmd: list[str], payload: dict | None) -> subprocess.CompletedProcess:
    """Run gh, sending the JSON payload through a temp file that is always removed."""
    if payload is None:
        return subprocess.run(cmd, capture_output=True, text=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        request = Path(tmpdir) / "request.json"
        request.write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.run([*cmd, "--input", str(request)], capture_output=True, text=True)


def gh_api(method: str, path: str, payload: dict | None = None) -> dict:
    cmd = ["gh", "api", path, "-X", method]
    result = _run_gh(cmd, payload)
    if result.returncode != 0:
        raise RuntimeError(f"gh api {method} {path}: {result.stderr.strip()}")
    return json.loads(result.stdout) if result.stdout.strip() else {}


def gh_graphql(query: str, variables: dict) -> dict:
    result = _run_gh(["gh", "api", "graphql"], {"query": query, "variables": variables})
    if result.returncode != 0:
        raise RuntimeError(f"graphql: {result.stderr.strip()}")
    data = json.loads(result.stdout)
    if data.get("errors"):
        raise RuntimeError(f"graphql errors: {data['errors']}")
    return data["data"]


def branch_exists(repo: str, branch: str) -> bool:
    """Return True if the branch exists. Refuse to touch a branch that holds anything but the
    dashboard image, so a mis-set --branch (or a pre-existing work branch) is never overwritten."""
    try:
        ref = gh_api("GET", f"repos/{repo}/git/ref/heads/{branch}")
    except RuntimeError as exc:
        if "Not Found" in str(exc) or "404" in str(exc):
            return False
        raise
    commit = gh_api("GET", f"repos/{repo}/git/commits/{ref['object']['sha']}")
    tree = gh_api("GET", f"repos/{repo}/git/trees/{commit['tree']['sha']}")
    paths = {entry["path"] for entry in tree.get("tree", [])}
    if paths - {"pr-dashboard.png"}:
        raise RuntimeError(
            f"branch '{branch}' holds files other than pr-dashboard.png ({sorted(paths)}); "
            "refusing to overwrite it. Use a dedicated branch name."
        )
    return True


def publish_image(repo: str, png: Path, branch: str) -> str:
    exists = branch_exists(repo, branch)
    blob = gh_api(
        "POST",
        f"repos/{repo}/git/blobs",
        {"content": base64.b64encode(png.read_bytes()).decode(), "encoding": "base64"},
    )
    tree = gh_api(
        "POST",
        f"repos/{repo}/git/trees",
        {"tree": [{"path": "pr-dashboard.png", "mode": "100644", "type": "blob", "sha": blob["sha"]}]},
    )
    commit = gh_api(
        "POST", f"repos/{repo}/git/commits", {"message": "pr dashboard snapshot", "tree": tree["sha"], "parents": []}
    )
    sha = commit["sha"]
    if exists:
        gh_api("PATCH", f"repos/{repo}/git/refs/heads/{branch}", {"sha": sha, "force": True})
    else:
        gh_api("POST", f"repos/{repo}/git/refs", {"ref": f"refs/heads/{branch}", "sha": sha})
    return sha


def update_discussion(discussion_id: str, body: str) -> str:
    query = """
    mutation($discussionId: ID!, $body: String!) {
      updateDiscussion(input: {discussionId: $discussionId, body: $body}) {
        discussion { url }
      }
    }
    """
    data = gh_graphql(query, {"discussionId": discussion_id, "body": body})
    return data["updateDiscussion"]["discussion"]["url"]


def find_or_create_discussion(repo: str, title: str) -> str:
    """Return the node ID of the discussion with this exact title, creating it if absent.

    Lets the workflow bootstrap its own discussion on first run instead of requiring a
    human to pre-create it. Category: Announcements & Releases.
    """
    owner, name = repo.split("/")
    found = gh_graphql(
        """
        query($q: String!) {
          search(query: $q, type: DISCUSSION, first: 10) {
            nodes { ... on Discussion { id title } }
          }
        }
        """,
        {"q": f"repo:{repo} in:title {title}"},
    )
    for node in found["search"]["nodes"]:
        if node.get("title") == title:
            return node["id"]

    meta = gh_graphql(
        """
        query($owner: String!, $name: String!) {
          repository(owner: $owner, name: $name) {
            id
            discussionCategories(first: 20) { nodes { id name } }
          }
        }
        """,
        {"owner": owner, "name": name},
    )
    repo_id = meta["repository"]["id"]
    categories = meta["repository"]["discussionCategories"]["nodes"]
    category = next((c["id"] for c in categories if c["name"] == "Announcements & Releases"), categories[0]["id"])
    body = (
        "Live single-screen snapshot of open pull requests, refreshed by the `PR dashboard` "
        "workflow. The image and table below update in place.\n\n"
        "_Bot comments (CodeRabbit, Greptile) are advisory. Human approval + green required CI = merge._"
    )
    created = gh_graphql(
        """
        mutation($repositoryId: ID!, $categoryId: ID!, $title: String!, $body: String!) {
          createDiscussion(input: {repositoryId: $repositoryId, categoryId: $categoryId, title: $title, body: $body}) {
            discussion { id }
          }
        }
        """,
        {"repositoryId": repo_id, "categoryId": category, "title": title, "body": body},
    )
    return created["createDiscussion"]["discussion"]["id"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="mflux-community/mflux")
    parser.add_argument("--out", default="pr-dashboard-out")
    parser.add_argument("--discussion-id", default=None, help="override; otherwise find-or-create by title")
    parser.add_argument("--title", default="PR Dashboard")
    parser.add_argument("--branch", default="pr-dashboard")
    args = parser.parse_args()

    out = Path(args.out)
    png = out / "pr-dashboard.png"
    md = (out / "pr-dashboard.md").read_text(encoding="utf-8")
    if not png.exists():
        print(f"::error::{png} not found; run generate.py first", file=sys.stderr)
        return 1

    discussion_id = args.discussion_id or find_or_create_discussion(args.repo, args.title)
    sha = publish_image(args.repo, png, args.branch)
    # Pin the image to the commit, not the branch: if the discussion update later fails,
    # the old table keeps matching the old image instead of pointing at newer branch bytes.
    raw = f"https://raw.githubusercontent.com/{args.repo}/{sha}/pr-dashboard.png"
    body = f"![mflux PR dashboard]({raw})\n\n{md}"
    url = update_discussion(discussion_id, body)
    print(f"published {sha[:12]} → {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
