import os

os.environ["HF_HUB_OFFLINE"] = "1"  # any accidental download fails instead of running

import pytest
import torch

torch.set_num_threads(1)  # tensors are tiny; keeps results deterministic and parallel runs polite

_max_errors = {}


@pytest.fixture
def check_close():
    """Assert max |actual - expected| <= tol and remember the largest error per label."""

    def check(label, actual, expected, tol):
        assert actual.shape == expected.shape
        error = (actual.double() - expected.double()).abs().max().item()
        assert error <= tol, f"{label}: max abs error {error:.3e} > {tol:.3e}"
        _max_errors[label] = max(error, _max_errors.get(label, 0.0))

    return check


def pytest_terminal_summary(terminalreporter):
    if _max_errors:
        terminalreporter.section("maximum absolute errors")
        for label, error in sorted(_max_errors.items()):
            terminalreporter.write_line(f"{label:<48} {error:.3e}")
