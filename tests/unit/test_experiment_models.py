import pytest
from pydantic import ValidationError

from promptdrift.models.experiment import ExperimentConfig


@pytest.mark.parametrize("value", [0, -1, None, True, "3", 1.5])
def test_request_budget_is_positive_integer(value):
    arm = {"provider": {"type": "mock"}}
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({"control": arm, "candidate": arm, "request_budget": value})


@pytest.mark.parametrize("options", [{"request_budget": 1}, {"concurrency": 2}, {"typo": True}])
def test_arm_rejects_conflicting_limits_and_unknown_fields(options):
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(
            {
                "control": {"provider": {"type": "mock", **options}},
                "candidate": {"provider": {"type": "mock"}},
                "request_budget": 2,
            }
        )
