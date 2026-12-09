import pytest

import tilelang.testing


class _Stub:
    """A feature with fixed availability: requires_any reads long_name and marks()."""

    def __init__(self, long_name, available):
        self.long_name = long_name
        self.available = available

    def marks(self):
        return [] if self.available else [pytest.mark.skipif(True, reason=f"{self.long_name} not present")]


AVAILABLE = _Stub("Always available", True)
MISSING = _Stub("Never available", False)


def test_requires_any_marks():
    assert tilelang.testing.requires_any(MISSING, AVAILABLE).marks() == []
    marks = tilelang.testing.requires_any(MISSING).marks()
    assert len(marks) == 1 and marks[0].name == "skipif" and "Never available" in marks[0].kwargs["reason"]


@pytest.mark.parametrize(
    "case",
    ["plain", pytest.param("gated", marks=tilelang.testing.requires_any(MISSING).marks())],
)
def test_requires_any_marks_gate_one_param(case):
    assert case == "plain"
