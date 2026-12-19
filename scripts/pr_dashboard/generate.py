"""Generate the mflux PR dashboard: a single-screen PNG (+ HTML + MD + JSON) of open PRs.

Read-only against GitHub via the `gh` CLI. Renders with matplotlib (already a runtime
dependency), so there is nothing extra to install locally or in CI.

Usage:
    python scripts/pr_dashboard/generate.py --repo mflux-community/mflux --out DIR

Writes DIR/pr-dashboard.png, DIR/pr-dashboard.html, DIR/pr-dashboard.md, DIR/pr-dashboard.json and prints
a one-line summary. The scheduled workflow and `just pr-dashboard` both call this.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_CHECKS = {"lint", "tests", "py311-smoke", "release-note", "extract"}
BOT_CHECKS = {"CodeRabbit", "Greptile"}

GREEN = "#2da44e"
RED = "#cf222e"
YELLOW = "#bf8700"
GREY = "#6e7781"
INK = "#1f2328"
MUTED = "#57606a"
PAPER = "#ffffff"
BAND = "#f6f8fa"
ROW_ALT = "#fbfcfd"
ACCENT = "#0969da"


def gh_json(args: list[str]) -> object:
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {result.stderr.strip()}")
    return json.loads(result.stdout) if result.stdout.strip() else None


def days_since(iso: str | None, now: datetime) -> int:
    if not iso:
        return 0
    then = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return max(0, (now - then).days)


def check_state(entry: dict) -> str:
    """Normalise one statusCheckRollup entry to success/failure/pending/other."""
    if "conclusion" in entry or "status" in entry:  # CheckRun
        conclusion = (entry.get("conclusion") or "").upper()
        status = (entry.get("status") or "").upper()
        if conclusion in {"FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ERROR"}:
            return "failure"
        if conclusion in {"SUCCESS", "NEUTRAL"}:
            return "success"
        if conclusion == "SKIPPED":
            return "skipped"  # a skipped required check is not green
        if conclusion == "CANCELLED":
            return "cancelled"
        if conclusion == "ACTION_REQUIRED" or status != "COMPLETED":
            return "pending"
        return "other"
    state = (entry.get("state") or "").upper()  # StatusContext
    if state in {"FAILURE", "ERROR"}:
        return "failure"
    if state == "SUCCESS":
        return "success"
    if state == "PENDING":
        return "pending"
    return "other"


def check_name(entry: dict) -> str:
    return entry.get("name") or entry.get("context") or ""


def latest_required(rollup: list[dict]) -> list[dict]:
    """Keep only the newest entry per required check. GitHub keeps every rerun in the
    rollup, so an old failure must not hide a newer success. Entries sort by start time;
    entries without a time keep their rollup order."""
    latest: dict[str, tuple[tuple[str, int], dict]] = {}
    for index, entry in enumerate(rollup):
        name = check_name(entry)
        if name not in REQUIRED_CHECKS:
            continue
        key = (entry.get("startedAt") or "", index)
        if name not in latest or key >= latest[name][0]:
            latest[name] = (key, entry)
    return [entry for _, entry in latest.values()]


_MD_ENTITIES = {"<": "&lt;", ">": "&gt;", "&": "&amp;", "@": "&#64;"}


def md_escape(text: str) -> str:
    """Make contributor text inert in Markdown: no links, HTML, emphasis, mentions or table breaks."""
    out = []
    for char in " ".join(text.split()):
        if char in _MD_ENTITIES:
            out.append(_MD_ENTITIES[char])
        elif char in "\\`*_{}[]()#+-!|~":
            out.append("\\" + char)
        else:
            out.append(char)
    # GFM autolinks bare URLs (http://, https://, www.), so break those markers too.
    return re.sub(r"(?i)\b(www)\.", r"\1\\.", "".join(out).replace("://", "\\://"))


def derive_ci(rollup: list[dict]) -> tuple[str, str]:
    """Return (dot_color, label) from the required CI checks only; bots are advisory."""
    relevant = latest_required(rollup)
    if not relevant:
        return GREY, "no CI yet"
    states = [check_state(e) for e in relevant]
    if "failure" in states:
        return RED, "failing"
    # A subset of successful checks is not a pass: every required check must be present.
    if not REQUIRED_CHECKS.issubset({check_name(e) for e in relevant}):
        return YELLOW, "incomplete"
    if "pending" in states:
        return YELLOW, "pending"
    if "skipped" in states:
        return YELLOW, "skipped"
    if all(s == "success" for s in states):
        return GREEN, "passing"
    if "cancelled" in states:
        return YELLOW, "cancelled"
    return GREY, "unknown"


def is_bot_login(login: str) -> bool:
    lowered = login.lower()
    return lowered.endswith("[bot]") or lowered.startswith(("coderabbit", "greptile"))


def changes_addressed(reviews: list[dict], commits: list[dict]) -> bool:
    """True when every human change request is older than the newest commit, so the author has
    pushed since and the PR waits on the reviewer. GitHub's reviewDecision stays
    CHANGES_REQUESTED until the reviewer reviews again, so it alone cannot tell these apart."""
    latest: dict[str, dict] = {}
    for review in sorted(reviews, key=lambda r: r.get("submittedAt") or ""):
        login = (review.get("author") or {}).get("login", "")
        if is_bot_login(login) or review.get("state") not in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
            continue
        latest[login] = review
    requested = [
        r["submittedAt"] for r in latest.values() if r["state"] == "CHANGES_REQUESTED" and r.get("submittedAt")
    ]
    pushed = max((c.get("committedDate") or "" for c in commits), default="")
    return bool(requested) and bool(pushed) and all(pushed > when for when in requested)


def pr_changes_addressed(repo: str, number: int) -> bool:
    """Fetch reviews and commits for one PR. Done per PR, and only for PRs with a change request:
    asking for reviews and commits in the 1000-PR list query exceeds the GraphQL node limit."""
    try:
        detail = gh_json(["pr", "view", str(number), "-R", repo, "--json", "latestReviews,commits"]) or {}
    except RuntimeError:
        return False
    return changes_addressed(detail.get("latestReviews") or [], detail.get("commits") or [])


def derive_waiting(ci_label: str, review: str, labels: list[str], draft: bool, addressed: bool = False) -> str:
    if draft:
        return "draft"
    # Cancelled and skipped required checks need a maintainer re-run, not author changes.
    if ci_label in {"pending", "incomplete", "no CI yet", "cancelled", "skipped"}:
        return "CI / approval"
    if ci_label in {"failing", "unknown"}:
        return "author (CI)"
    if review == "CHANGES_REQUESTED" or "fixes-requested" in labels:
        return "re-review" if addressed else "author (changes)"
    if review == "APPROVED":
        return "READY TO MERGE"
    if "waiting-author" in labels:
        return "author"
    return "reviewer"


def collect(repo: str, now: datetime) -> dict:
    prs = gh_json(
        [
            "pr",
            "list",
            "-R",
            repo,
            "--state",
            "open",
            "--limit",
            "1000",
            "--json",
            "number,title,author,createdAt,updatedAt,isDraft,reviewDecision,labels,"
            "additions,deletions,changedFiles,headRepositoryOwner,url,statusCheckRollup",
        ]
    )
    rows = []
    for pr in prs or []:
        labels = [lab["name"] for lab in pr.get("labels", [])]
        ci_color, ci_label = derive_ci(pr.get("statusCheckRollup") or [])
        review = pr.get("reviewDecision") or "NONE"
        draft = pr.get("isDraft", False)
        addressed = review == "CHANGES_REQUESTED" and pr_changes_addressed(repo, pr["number"])
        waiting = derive_waiting(ci_label, review, labels, draft, addressed)
        rows.append(
            {
                "number": pr["number"],
                "title": pr["title"],
                "author": pr["author"]["login"],
                "age": days_since(pr.get("createdAt"), now),
                "last": days_since(pr.get("updatedAt"), now),
                "draft": pr.get("isDraft", False),
                "ci_color": ci_color,
                "ci_label": ci_label,
                "review": review,
                "waiting": waiting,
                "adds": pr.get("additions", 0),
                "dels": pr.get("deletions", 0),
                "files": pr.get("changedFiles", 0),
                "labels": labels,
                "url": pr.get("url", ""),
                "fork": (pr.get("headRepositoryOwner") or {}).get("login", ""),
            }
        )

    order = {
        "READY TO MERGE": 0,
        "reviewer": 1,
        "re-review": 1,
        "author (changes)": 2,
        "author (CI)": 3,
        "author": 3,
        "CI / approval": 4,
        "draft": 5,
    }
    rows.sort(key=lambda r: (order.get(r["waiting"], 5), -r["age"]))

    main_run = gh_json(
        [
            "run",
            "list",
            "-R",
            repo,
            "--branch",
            "main",
            "--workflow",
            "tests.yml",
            "--limit",
            "1",
            "--json",
            "conclusion,createdAt,displayTitle",
        ]
    )
    if main_run:
        concl = (main_run[0].get("conclusion") or "").lower()
        main_color = {"success": GREEN, "failure": RED, "cancelled": YELLOW}.get(concl, GREY)
        main_label = concl or "in progress"
        main_when = days_since(main_run[0].get("createdAt"), now)
    else:
        main_color, main_label, main_when = GREY, "no run", 0

    counts = {
        "open": len(rows),
        "ready": sum(r["waiting"] == "READY TO MERGE" for r in rows),
        "author": sum(r["waiting"].startswith("author") for r in rows),
        "reviewer": sum(r["waiting"] in {"reviewer", "re-review"} for r in rows),
        "ci": sum(r["waiting"] == "CI / approval" for r in rows),
    }
    return {
        "repo": repo,
        "generated": now.strftime("%Y-%m-%d %H:%M"),
        "rows": rows,
        "counts": counts,
        "partial": len(prs or []) >= 1000,
        "main": {"color": main_color, "label": main_label, "age": main_when},
    }


def trunc(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


REVIEW_WORD = {
    "APPROVED": "approved",
    "CHANGES_REQUESTED": "changes req.",
    "REVIEW_REQUIRED": "needs review",
    "NONE": "no review",
}


def render_png(data: dict, path: Path) -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"]})
    rows = data["rows"]
    n = len(rows)
    row_h = 0.42
    header_h = 1.7
    col_h = 0.46
    footer_h = 0.7
    height = header_h + col_h + max(n, 1) * row_h + footer_h
    fig = plt.figure(figsize=(15, height), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 150)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.patch.set_facecolor(PAPER)
    ax.add_patch(Rectangle((0, 0), 150, height, facecolor=PAPER, edgecolor="none"))

    top = height
    ax.add_patch(Rectangle((0, top - header_h), 150, header_h, facecolor=BAND, edgecolor="none"))
    ax.text(2, top - 0.55, "mflux PR dashboard", fontsize=17, fontweight="bold", color=INK, va="center")
    ax.text(148, top - 0.55, data["generated"] + " UTC", fontsize=9, color=MUTED, va="center", ha="right")
    c = data["counts"]
    summary = (
        f"{c['open']} open   ·   {c['ready']} ready to merge   ·   {c['author']} waiting on author"
        f"   ·   {c['reviewer']} waiting on reviewer   ·   {c['ci']} blocked on CI/approval"
    )
    if data.get("partial"):
        summary += "   ·   PARTIAL (1000 cap)"
    ax.text(2, top - 1.05, summary, fontsize=10, color=INK, va="center")
    m = data["main"]
    ax.plot([2.6], [top - 1.45], marker="o", markersize=9, color=m["color"])
    ax.text(4, top - 1.45, f"main: {m['label']} (last run {m['age']}d ago)", fontsize=10, color=MUTED, va="center")

    cols = [
        (2, "#"),
        (8, "TITLE"),
        (60, "AUTHOR"),
        (76, "AGE"),
        (82, "LAST"),
        (89, "CI"),
        (100, "REVIEW"),
        (113, "WAITING ON"),
    ]
    y = top - header_h - 0.28
    for x, label in cols:
        ax.text(x, y, label, fontsize=9, fontweight="bold", color=MUTED, va="center")
    ax.text(148, y, "SIZE", fontsize=9, fontweight="bold", color=MUTED, va="center", ha="right")
    y -= 0.18
    ax.plot([2, 148], [y, y], color="#d0d7de", linewidth=0.8)

    if not rows:
        ax.text(2, y - row_h / 2, "No open pull requests.", fontsize=11, color=MUTED, va="center")
    for i, r in enumerate(rows):
        ry = y - (i + 1) * row_h
        if i % 2 == 1:
            ax.add_patch(Rectangle((0, ry), 150, row_h, facecolor=ROW_ALT, edgecolor="none"))
        cy = ry + row_h / 2
        ready = r["waiting"] == "READY TO MERGE"
        ax.text(2, cy, str(r["number"]), fontsize=10, color=ACCENT, va="center")
        title = trunc(r["title"], 50) + (" [draft]" if r["draft"] else "")
        ax.text(8, cy, title, fontsize=10, color=INK, va="center", parse_math=False)
        ax.text(60, cy, trunc(r["author"], 14), fontsize=10, color=MUTED, va="center", parse_math=False)
        ax.text(76, cy, f"{r['age']}d", fontsize=10, color=MUTED, va="center")
        ax.text(82, cy, f"{r['last']}d", fontsize=10, color=MUTED, va="center")
        ax.plot([89.6], [cy], marker="o", markersize=8, color=r["ci_color"])
        ax.text(91, cy, r["ci_label"], fontsize=9, color=INK, va="center")
        ax.text(100, cy, REVIEW_WORD.get(r["review"], r["review"]), fontsize=9, color=INK, va="center")
        ax.text(
            113,
            cy,
            trunc(r["waiting"], 16),
            fontsize=9,
            color=GREEN if ready else INK,
            fontweight="bold" if ready else "normal",
            va="center",
        )
        ax.text(148, cy, f"+{r['adds']}/-{r['dels']} {r['files']}f", fontsize=8, color=MUTED, va="center", ha="right")

    foot_y = y - max(n, 1) * row_h - 0.35
    ax.plot([2, 148], [foot_y + 0.18, foot_y + 0.18], color="#d0d7de", linewidth=0.8)
    ax.text(
        2,
        foot_y - 0.1,
        "Bot comments (CodeRabbit, Greptile) are advisory. Human approval + green required CI = merge.",
        fontsize=8.5,
        color=MUTED,
        va="center",
    )

    fig.savefig(path, dpi=100, facecolor=PAPER)
    plt.close(fig)


def render_html(data: dict, path: Path) -> None:
    c = data["counts"]
    rows_html = []
    for r in data["rows"]:
        ready = r["waiting"] == "READY TO MERGE"
        rows_html.append(
            "<tr>"
            f"<td><a href='{html.escape(r['url'])}'>#{r['number']}</a></td>"
            f"<td>{html.escape(trunc(r['title'], 70))}{' [draft]' if r['draft'] else ''}</td>"
            f"<td>{html.escape(r['author'])}</td>"
            f"<td>{r['age']}d</td><td>{r['last']}d</td>"
            f"<td><span class='dot' style='background:{r['ci_color']}'></span>{html.escape(r['ci_label'])}</td>"
            f"<td>{html.escape(REVIEW_WORD.get(r['review'], r['review']))}</td>"
            f"<td class='{'ready' if ready else ''}'>{html.escape(r['waiting'])}</td>"
            f"<td>+{r['adds']}/-{r['dels']} {r['files']}f</td>"
            "</tr>"
        )
    m = data["main"]
    doc = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>mflux PR dashboard</title><style>
:root{{color-scheme:light dark}}
body{{font:14px/1.5 ui-monospace,'DejaVu Sans Mono',Menlo,monospace;margin:0;padding:24px;background:#fff;color:#1f2328}}
@media(prefers-color-scheme:dark){{body{{background:#0d1117;color:#e6edf3}}}}
h1{{font-size:20px;margin:0 0 4px}} .meta{{color:#57606a;font-size:12px}}
.summary{{margin:12px 0}} .dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}}
table{{border-collapse:collapse;width:100%;margin-top:12px}}
th,td{{text-align:left;padding:6px 10px;border-bottom:1px solid #d0d7de;font-size:13px;white-space:nowrap}}
th{{color:#57606a;font-size:11px;text-transform:uppercase}}
td.ready{{color:#2da44e;font-weight:700}} a{{color:#0969da;text-decoration:none}}
.scroll{{overflow-x:auto}} footer{{margin-top:16px;color:#57606a;font-size:12px}}
</style></head><body>
<h1>mflux PR dashboard</h1>
<div class='meta'>{html.escape(data["repo"])} · generated {html.escape(data["generated"])} UTC</div>
<div class='summary'>{c["open"]} open · {c["ready"]} ready to merge · {c["author"]} waiting on author · {c["reviewer"]} waiting on reviewer · {c["ci"]} blocked on CI/approval</div>
<div><span class='dot' style='background:{m["color"]}'></span>main: {html.escape(m["label"])} (last run {m["age"]}d ago)</div>
<div class='scroll'><table><thead><tr><th>#</th><th>Title</th><th>Author</th><th>Age</th><th>Last</th><th>CI</th><th>Review</th><th>Waiting on</th><th>Size</th></tr></thead>
<tbody>{"".join(rows_html) if rows_html else "<tr><td colspan='9'>No open pull requests.</td></tr>"}</tbody></table></div>
<footer>Bot comments (CodeRabbit, Greptile) are advisory. Human approval + green required CI = merge.</footer>
</body></html>"""
    path.write_text(doc, encoding="utf-8")


def render_md(data: dict, path: Path) -> None:
    c = data["counts"]
    m = data["main"]
    lines = [
        f"**{c['open']} open** · {c['ready']} ready to merge · {c['author']} waiting on author "
        f"· {c['reviewer']} waiting on reviewer · {c['ci']} blocked on CI/approval",
        f"main: **{m['label']}** (last run {m['age']}d ago) · generated {data['generated']} UTC",
        "",
        "| # | Title | Author | Age | CI | Review | Waiting on |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in data["rows"]:
        title = md_escape(trunc(r["title"], 60))
        lines.append(
            f"| [#{r['number']}]({r['url']}) | {title} | {r['author']} | {r['age']}d "
            f"| {r['ci_label']} | {REVIEW_WORD.get(r['review'], r['review'])} | {r['waiting']} |"
        )
    if not data["rows"]:
        lines.append("| — | No open pull requests. | | | | | |")
    lines += ["", "_Bot comments (CodeRabbit, Greptile) are advisory. Human approval + green required CI = merge._"]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="mflux-community/mflux")
    parser.add_argument("--out", default="pr-dashboard-out")
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    data = collect(args.repo, now)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pr-dashboard.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    render_html(data, out / "pr-dashboard.html")
    render_md(data, out / "pr-dashboard.md")
    render_png(data, out / "pr-dashboard.png")
    c = data["counts"]
    print(f"{c['open']} open · {c['ready']} ready · main {data['main']['label']} → {out}/pr-dashboard.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
