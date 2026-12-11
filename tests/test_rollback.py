"""Tests for the rollback (ml/rollback.py), on the temporary registry of conftest.py.

Each test builds a registry shaped like the real one:
    v1 approved            (an earlier champion)
    v2 NOT approved        (a candidate that failed the gates)
    v3 approved, champion  (the current champion)
"""

import itertools

import pytest
from mlflow import MlflowClient

from helpers import TEST_EXPERIMENT
from ml.register_model import register_pipeline
from ml.rollback import RollbackRefused, approved_versions, champion_version, main, rollback

_names = itertools.count(1)


@pytest.fixture
def name(registry):
    n = f"tajweed-rollback-test-{next(_names)}"
    register_pipeline(n, test_model=True, dataset_version="v1", experiment=TEST_EXPERIMENT, approved=True)
    register_pipeline(n, test_model=True, dataset_version="v2", experiment=TEST_EXPERIMENT, approved=False)
    register_pipeline(n, test_model=True, dataset_version="v2", experiment=TEST_EXPERIMENT, approved=True,
                      alias="champion")
    return n


def test_default_goes_back_to_the_previous_approved_version(name):
    result = rollback(name, reason="test")
    assert (result["champion_before"], result["champion_after"]) == ("3", "1")   # skips unapproved v2
    assert champion_version(name) == "1"
    v1 = MlflowClient().get_model_version(name, "1")
    assert v1.tags["rolled_back_from"] == "3" and v1.tags["rollback_reason"] == "test"
    run = MlflowClient().get_run(result["run_id"])
    assert run.data.tags["purpose"] == "rollback" and run.data.tags["champion_after"] == "1"


def test_roll_forward_to_a_chosen_approved_version(name):
    rollback(name, to="1")
    result = rollback(name, to="3", reason="forward again")
    assert champion_version(name) == "3" and result["champion_before"] == "1"


@pytest.mark.parametrize("to, message", [
    ("2", "not approved"),            # a candidate that failed the gates never goes live
    ("3", "already the champion"),
    ("99", "does not exist"),
])
def test_refused_rollbacks_change_nothing(name, to, message):
    with pytest.raises(RollbackRefused, match=message):
        rollback(name, to=to)
    assert champion_version(name) == "3"


def test_no_older_approved_version_is_refused(registry):
    n = f"tajweed-rollback-test-{next(_names)}"
    register_pipeline(n, test_model=True, experiment=TEST_EXPERIMENT, approved=True, alias="champion")
    with pytest.raises(RollbackRefused, match="no approved version older"):
        rollback(n)


def test_no_champion_is_refused(registry):
    n = f"tajweed-rollback-test-{next(_names)}"
    register_pipeline(n, test_model=True, experiment=TEST_EXPERIMENT, approved=True)
    with pytest.raises(RollbackRefused, match="no champion"):
        rollback(n)


def test_approved_versions_lists_only_approved_ones_in_order(name):
    assert [v.version for v in approved_versions(name)] in (["1", "3"], [1, 3])


def test_cli_exit_codes(name, capsys):
    assert main(["--name", name, "--to", "2"]) == 1                 # refused
    assert "ROLLBACK REFUSED" in capsys.readouterr().out
    assert champion_version(name) == "3"
    assert main(["--name", name, "--list"]) == 0
    assert "<- champion" in capsys.readouterr().out
    assert main(["--name", name]) == 0
    assert champion_version(name) == "1"
