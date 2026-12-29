"""The profile is explicit. A custom PDF must never add installed private books."""

from pathlib import Path
import pytest
from equisymbol.document_eye.room import options


def test_minimal_and_native_profiles():
    for simple in ([], ["--cpu"]):
        data = options(simple)
        assert not any(
            [
                data.library,
                data.history,
                data.fields,
                data.semantic,
                data.compose,
                data.navigate,
            ]
        )
    native = options(["--workspace", "--cpu"])
    assert native.compose and native.navigate and native.cpu
    assert not any(
        [
            native.semantic,
            native.search_pdf,
            native.screenshot,
            native.pdf,
            native.library,
            native.fields,
            native.history,
        ]
    )
    old = options(["--cpu", "--library", "--navigate"])
    assert old.navigate and old.library and not old.compose


def test_all_versus_custom():
    full = options(["--workspace"])
    assert all(
        [
            full.compose,
            full.navigate,
            full.screenshot,
            full.library,
            full.history,
            full.fields,
            full.search_pdf,
            full.semantic,
        ]
    )
    assert not full.cpu
    for flags in (
        ["--pdf", "one.pdf", "--workspace"],
        ["--workspace", "--pdf", "one.pdf"],
    ):
        chosen = options(flags)
        assert chosen.pdf == [Path("one.pdf")] and chosen.compose and chosen.semantic
        assert not chosen.library and not chosen.history and not chosen.fields


@pytest.mark.parametrize(
    "bad",
    [
        ["--workspace", "--pdf", "book.pdf", "--library"],
        ["--cpu", "--workspace", "--semantic"],
        ["--semantic"],
        ["--cpu", "--search-pdf"],
        ["--workspace", "--port", "23"],
    ],
)
def test_bad_options(bad):
    with pytest.raises(SystemExit):
        options(bad)
