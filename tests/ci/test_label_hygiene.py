import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "label_hygiene", Path(__file__).resolve().parents[2] / "scripts" / "label_hygiene.py"
)
label_hygiene = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(label_hygiene)


def _review(login, state, user_type="User"):
    # Shape of GET /repos/{repo}/pulls/{n}/reviews entries (only the fields we read).
    return {"user": {"login": login, "type": user_type}, "state": state}


def _checks(conclusion="SUCCESS", workflow_overrides=None):
    workflows = {**label_hygiene.REQUIRED_CHECK_WORKFLOWS, **(workflow_overrides or {})}
    return [{"name": n, "workflowName": workflows[n], "conclusion": conclusion} for n in label_hygiene.REQUIRED_CHECKS]


def _desired(reviews, review_decision, monkeypatch, rollup=None):
    monkeypatch.setattr(label_hygiene, "gh", lambda args: [reviews])
    pr = {
        "number": 1,
        "state": "OPEN",
        "isDraft": False,
        "reviewDecision": review_decision,
        "statusCheckRollup": rollup if rollup is not None else _checks(),
        "humanReviews": label_hygiene.fetch_human_reviews("o/r", 1),
    }
    return label_hygiene.desired_labels(pr)


@pytest.mark.fast
def test_bot_approval_does_not_make_a_pr_ready(monkeypatch):
    assert _desired([_review("coderabbitai", "APPROVED", "Bot")], "APPROVED", monkeypatch) == set()


@pytest.mark.fast
def test_human_approval_with_green_ci_is_ready(monkeypatch):
    assert _desired([_review("maintainer", "APPROVED")], "APPROVED", monkeypatch) == {"ready-to-merge"}


@pytest.mark.fast
def test_human_approval_beats_a_bot_changes_request(monkeypatch):
    reviews = [_review("coderabbitai", "CHANGES_REQUESTED", "Bot"), _review("maintainer", "APPROVED")]
    assert _desired(reviews, "CHANGES_REQUESTED", monkeypatch) == {"ready-to-merge"}


@pytest.mark.fast
def test_bot_changes_request_alone_adds_no_labels_but_a_human_one_does(monkeypatch):
    assert _desired([_review("coderabbitai", "CHANGES_REQUESTED", "Bot")], "CHANGES_REQUESTED", monkeypatch) == set()
    assert _desired([_review("maintainer", "CHANGES_REQUESTED")], "CHANGES_REQUESTED", monkeypatch) == {
        "fixes-requested",
        "waiting-author",
    }


@pytest.mark.fast
def test_a_later_comment_review_keeps_the_earlier_human_approval(monkeypatch):
    reviews = [_review("maintainer", "APPROVED"), _review("maintainer", "COMMENTED")]
    assert _desired(reviews, "APPROVED", monkeypatch) == {"ready-to-merge"}


@pytest.mark.fast
@pytest.mark.parametrize("conclusion", ["SKIPPED", "NEUTRAL"])
def test_skipped_or_neutral_required_check_is_not_green(conclusion, monkeypatch):
    reviews = [_review("maintainer", "APPROVED")]
    assert _desired(reviews, "APPROVED", monkeypatch, _checks(conclusion)) == set()


@pytest.mark.fast
def test_a_same_named_check_from_another_workflow_does_not_count(monkeypatch):
    reviews = [_review("maintainer", "APPROVED")]
    rollup = _checks(workflow_overrides={"lint": "Some Other App"})
    assert _desired(reviews, "APPROVED", monkeypatch, rollup) == set()


@pytest.mark.fast
def test_a_newer_success_supersedes_an_older_failure(monkeypatch):
    reviews = [_review("maintainer", "APPROVED")]
    rollup = _checks()
    old_failure = {**rollup[0], "conclusion": "FAILURE", "startedAt": "2026-01-01T00:00:00Z"}
    rollup[0] = {**rollup[0], "startedAt": "2026-01-02T00:00:00Z"}
    assert _desired(reviews, "APPROVED", monkeypatch, [old_failure, *rollup]) == {"ready-to-merge"}
    assert _desired(reviews, "APPROVED", monkeypatch, [*rollup, old_failure]) == {"ready-to-merge"}


@pytest.mark.fast
def test_a_newer_failure_supersedes_an_older_success(monkeypatch):
    reviews = [_review("maintainer", "APPROVED")]
    rollup = _checks()
    old_success = {**rollup[0], "startedAt": "2026-01-01T00:00:00Z"}
    rollup[0] = {**rollup[0], "conclusion": "FAILURE", "startedAt": "2026-01-02T00:00:00Z"}
    assert _desired(reviews, "APPROVED", monkeypatch, [old_success, *rollup]) == {"waiting-author"}


@pytest.mark.fast
def test_push_after_a_change_request_clears_the_author_labels():
    reviews = [{"login": "m", "state": "CHANGES_REQUESTED", "submittedAt": "2026-12-19T10:00:00Z"}]
    assert label_hygiene.changes_addressed(reviews, "2026-12-19T12:00:00Z")
    assert not label_hygiene.changes_addressed(reviews, "2026-12-19T09:00:00Z")
    pr = {"state": "OPEN", "isDraft": False, "statusCheckRollup": _checks(), "humanReviews": reviews}
    assert label_hygiene.desired_labels({**pr, "changesAddressed": True}) == set()
    assert label_hygiene.desired_labels({**pr, "changesAddressed": False}) == {"fixes-requested", "waiting-author"}
