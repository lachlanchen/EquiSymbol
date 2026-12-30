import pytest
from pathlib import Path
from equisymbol import printed_lists as p
from research.list_application.recount import what


def test_quotes_options():
    _, options = p.options(
        ["--passage", "A B", "--read", "test.eqg", "--out", "some reply"]
    )
    assert options.out == Path("some reply") and options.read == Path("test.eqg")
    with pytest.raises(SystemExit):
        p.options(["--page", "x", "--passage", "x", "--ask", "q"])
    with pytest.raises(SystemExit):
        p.options(["--page", "x", "--ask", "q", "--read", "y"])


def test_first_changed_field():
    row = [[0, 1, "a", "b"]]
    assert what(row, []) == "count"
    assert what(row, [[1, 2, "c", "d"]]) == "location"
    assert what(row, [[0, 1, "c", "d"]]) == "cut"
    assert what(row, [[0, 1, "a", "d"]]) == "proposed"
    assert what(row, row) == "same"
