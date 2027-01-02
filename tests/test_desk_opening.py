"""Check inclusive profiles without importing a reader or linking to a GPU."""

from contextlib import ExitStack
import pytest
from research.desk_opening.profile import Recorder


class Toy:
    def __init__(self, value):
        self.value = value

    def emit(self):
        if self.value is None:
            raise ValueError("Empty")
        return self.value


def test_profiling_preserves_identity_and_costs():
    trace = Recorder()
    earlier = Toy.__init__
    with ExitStack() as stack:
        trace.wrap(stack, Toy, "__init__", "restore")
        trace.wrap(stack, Toy, "emit", "answer", lambda self: str(self.value))
        with trace.call("all"):
            assert Toy(1).emit() == 1
            with pytest.raises(ValueError, match="Empty"):
                Toy(None).emit()
    assert Toy.__init__ is earlier
    records = trace.totals()
    assert [r["name"] for r in records] == [
        "all",
        "restore",
        "answer.1",
        "restore",
        "answer.None",
    ]
    assert all(r["parent"] == 0 for r in records[1:])
    assert sum(x["self_s"] for x in records) == pytest.approx(records[0]["seconds"])


def test_record_validation():
    trace = Recorder()
    with pytest.raises(ValueError):
        trace.totals()
    with trace.call("top"):
        with trace.call("sub"):
            pass
    trace.records[0]["seconds"] = 0
    trace.records[1]["seconds"] = 1
    with pytest.raises(ValueError):
        trace.totals()
