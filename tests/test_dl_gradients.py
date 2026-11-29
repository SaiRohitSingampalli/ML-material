"""Every hand-written backward pass in the deep-learning code (interview_prep track 04) must pass a
central-difference gradient check — a failure fails the test run."""
import pytest

from conftest import load_script

D = load_script("dl_from_scratch")

CHECKS = D.run_gradient_checks()


@pytest.mark.parametrize("name, err", CHECKS, ids=[c[0] for c in CHECKS])
def test_gradient_check(name, err):
    assert err < D.GRAD_CHECK_TOL, f"{name}: relative error {err:.2e}"


def test_all_components_are_checked():
    assert len(CHECKS) == 9
