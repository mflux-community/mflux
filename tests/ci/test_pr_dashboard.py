import importlib.util
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2] / "scripts" / "pr_dashboard"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"pr_dashboard_{name}", _ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate = _load("generate")
publish = _load("publish")


def _rollup(conclusion="SUCCESS"):
    return [{"name": n, "conclusion": conclusion, "status": "COMPLETED"} for n in sorted(generate.REQUIRED_CHECKS)]


@pytest.mark.fast
def test_newer_success_supersedes_older_failure():
    rollup = _rollup()
    old = {**rollup[0], "conclusion": "FAILURE", "startedAt": "2026-01-01T00:00:00Z"}
    rollup[0] = {**rollup[0], "startedAt": "2026-01-02T00:00:00Z"}
    assert generate.derive_ci([old, *rollup])[1] == "passing"
    assert generate.derive_ci([*rollup, old])[1] == "passing"


@pytest.mark.fast
def test_newer_failure_supersedes_older_success():
    rollup = _rollup()
    old = {**rollup[0], "startedAt": "2026-01-01T00:00:00Z"}
    rollup[0] = {**rollup[0], "conclusion": "FAILURE", "startedAt": "2026-01-02T00:00:00Z"}
    assert generate.derive_ci([old, *rollup])[1] == "failing"


@pytest.mark.fast
def test_skipped_required_check_is_not_passing():
    assert generate.derive_ci(_rollup("SKIPPED"))[1] == "skipped"


@pytest.mark.fast
def test_md_escape_neutralises_markup_mentions_and_table_breaks():
    escaped = generate.md_escape("x | [a](http://e.co) <b>@user</b>\n`c`")
    assert "\n" not in escaped
    assert "<b>" not in escaped
    assert "@user" not in escaped
    assert "&#64;user" in escaped
    assert "[a](" not in escaped
    assert " | " not in escaped


@pytest.mark.fast
def test_md_escape_breaks_bare_url_autolinks():
    escaped = generate.md_escape("see https://e.co and www.e.co")
    assert "\\://" in escaped
    assert "www\\." in escaped
    assert "https://" not in escaped


def _fake_api(monkeypatch, tree_entries, heads):
    heads = iter(heads)

    def gh_api(method, path, payload=None):
        if path.startswith("repos/o/r/git/ref/heads/"):
            return {"object": {"sha": next(heads)}}
        if "/git/commits/" in path and method == "GET":
            return {"tree": {"sha": "t"}}
        if "/git/trees/" in path and method == "GET":
            return {"tree": tree_entries}
        if path.endswith("/git/blobs"):
            return {"sha": "b"}
        if path.endswith("/git/trees"):
            return {"sha": "nt"}
        if path.endswith("/git/commits"):
            return {"sha": "nc"}
        return {}

    monkeypatch.setattr(publish, "gh_api", gh_api)


_GOOD = [{"path": "pr-dashboard.png", "type": "blob", "mode": "100644"}]


@pytest.mark.fast
def test_branch_guard_rejects_a_directory_named_like_the_image(monkeypatch):
    _fake_api(monkeypatch, [{"path": "pr-dashboard.png", "type": "tree", "mode": "040000"}], ["a"])
    with pytest.raises(RuntimeError, match="refusing"):
        publish.validated_branch_sha("o/r", "b")


@pytest.mark.fast
def test_branch_guard_rejects_an_empty_tree(monkeypatch):
    _fake_api(monkeypatch, [], ["a"])
    with pytest.raises(RuntimeError, match="refusing"):
        publish.validated_branch_sha("o/r", "b")


@pytest.mark.fast
def test_branch_guard_accepts_the_dashboard_branch(monkeypatch):
    _fake_api(monkeypatch, _GOOD, ["a"])
    assert publish.validated_branch_sha("o/r", "b") == "a"


@pytest.mark.fast
def test_publish_refuses_the_force_update_if_the_branch_moved(monkeypatch, tmp_path):
    _fake_api(monkeypatch, _GOOD, ["a", "moved"])
    png = tmp_path / "pr-dashboard.png"
    png.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="changed during publish"):
        publish.publish_image("o/r", png, "b")


def _review(login, state, when):
    return {"author": {"login": login}, "state": state, "submittedAt": when}


@pytest.mark.fast
def test_push_after_a_change_request_means_waiting_on_the_reviewer():
    reviews = [_review("maintainer", "CHANGES_REQUESTED", "2026-12-19T15:00:00Z")]
    commits = [{"committedDate": "2026-12-19T20:00:00Z"}]
    assert generate.changes_addressed(reviews, commits)
    assert generate.derive_waiting("passing", "CHANGES_REQUESTED", [], False, True) == "re-review"


@pytest.mark.fast
def test_change_request_newer_than_the_last_push_waits_on_the_author():
    reviews = [_review("maintainer", "CHANGES_REQUESTED", "2026-12-19T21:00:00Z")]
    commits = [{"committedDate": "2026-12-19T20:00:00Z"}]
    assert not generate.changes_addressed(reviews, commits)
    assert generate.derive_waiting("passing", "CHANGES_REQUESTED", [], False, False) == "author (changes)"


@pytest.mark.fast
def test_bot_change_requests_and_later_human_approval_are_ignored():
    commits = [{"committedDate": "2026-12-19T20:00:00Z"}]
    assert not generate.changes_addressed(
        [_review("coderabbitai", "CHANGES_REQUESTED", "2026-12-19T10:00:00Z")], commits
    )
    reviews = [
        _review("maintainer", "CHANGES_REQUESTED", "2026-12-19T10:00:00Z"),
        _review("maintainer", "APPROVED", "2026-12-19T22:00:00Z"),
    ]
    assert not generate.changes_addressed(reviews, commits)
