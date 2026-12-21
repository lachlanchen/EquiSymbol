from time import perf_counter
from zipfile import ZipFile
import pytest
from research.reading_desk import run, verify
from research.visual_dialogue.common import orjson

from test_reading_desk import owner as owner

pytest_plugins = ["test_shared_reader"]


def test_roundtrip(owner, page, tmp_path):  # noqa: F811
    pages = [[dict(index=24, rgb="ok"), dict(index=77, rgb="ok")]]
    path = tmp_path / "s.zip"
    with ZipFile(path, "x") as z:
        row = run.trial(owner, page, ["What?", "How?"], z, set(), perf_counter)
    row.update(i=0, indices=[24, 77], rgb="ok", scan_s=0)
    row = orjson.loads(orjson.dumps(row))
    width = 3 * 2 * 1 * 16 * 4
    with ZipFile(path) as z:
        results = verify.summarize([row], z, pages, byte_width=width)
        assert results["independent_parity"] and results["counts"]["follow_ups"] == 1
        row["steps"]["last"]["reused"] += 1
        with pytest.raises(AssertionError):
            verify.summarize([row], z, pages, byte_width=width)
        row["steps"]["last"]["reused"] -= 1
        row["steps"]["again"]["record"]["feedback"][0] += 1
        with pytest.raises(ValueError):
            verify.summarize([row], z, pages, byte_width=width)
