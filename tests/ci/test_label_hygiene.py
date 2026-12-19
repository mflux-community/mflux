import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "label_hygiene", Path(__file__).resolve().parents[2] / "scripts" / "label_hygiene.py"
)
label_hygiene = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(label_hygiene)

BOT = {"login": "coderabbitai", "is_bot": True}
HUMAN = {"login": "maintainer", "is_bot": False}


def _pr(review_decision, reviews, conclusion="SUCCESS"):
    return {
        "state": "OPEN",
        "isDraft": False,
        "reviewDecision": review_decision,
        "latestReviews": [{"author": a, "state": s} for a, s in reviews],
        "statusCheckRollup": [{"name": n, "conclusion": conclusion} for n in label_hygiene.REQUIRED_CHECKS],
    }


@pytest.mark.fast
def test_bot_approval_does_not_make_a_pr_ready():
    assert label_hygiene.desired_labels(_pr("APPROVED", [(BOT, "APPROVED")])) == set()


@pytest.mark.fast
def test_human_approval_with_green_ci_is_ready():
    assert label_hygiene.desired_labels(_pr("APPROVED", [(HUMAN, "APPROVED")])) == {"ready-to-merge"}


@pytest.mark.fast
def test_bot_changes_request_is_ignored_but_human_one_counts():
    assert label_hygiene.desired_labels(_pr("CHANGES_REQUESTED", [(BOT, "CHANGES_REQUESTED")])) == set()
    assert label_hygiene.desired_labels(_pr("CHANGES_REQUESTED", [(HUMAN, "CHANGES_REQUESTED")])) == {
        "fixes-requested",
        "waiting-author",
    }


@pytest.mark.fast
@pytest.mark.parametrize("conclusion", ["SKIPPED", "NEUTRAL"])
def test_skipped_or_neutral_required_check_is_not_green(conclusion):
    assert label_hygiene.desired_labels(_pr("APPROVED", [(HUMAN, "APPROVED")], conclusion)) == set()
