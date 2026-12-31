"""Exercise privacy and replay guards without accessing the live model."""

import json
import pytest
from research.visual_desk import publish as p


def test_nonverbatim_original_drawing():
    row = dict(unidentified=1, answer="a", phone=False, drawings=2)
    case = dict(
        items=[row, dict(phone=True)],
        n=2,
        answered=1,
        ink=2,
        reuse=dict(selected="b", from_ink="b", original="a"),
    )
    assert p.rows_for("books", case)["single_drawing_reused"]
    case["reuse"]["from_ink"] = "c"
    with pytest.raises(AssertionError):
        p.rows_for("books", case)


def test_offline_download_coverage(tmp_path):
    data = {}
    checks = []
    for name in ("first", "second", "3", "4", "5", "6"):
        root = tmp_path / name
        root.mkdir()
        (root / "reading.html").write_bytes(b"page")
        (root / "return.json").write_bytes(b"{}")
        data[name] = dict(page=p.digest(b"page"), trace=p.digest(b"{}"), bytes=4)
        files = {
            "page.eqg": "a",
            "question.eqg": "b",
            "answer.eqg": "c",
            "answer.png": "d",
        }
        for phone in (True, False):
            checks.append(dict(key=name, phone=phone, offline=True, files=files.copy()))
    live = dict(return_packet="c", rows=data)
    off = dict(inputs="pin", checks=checks, n=12, files=48)
    table = dict(leaf=(live, tmp_path, "pin"), offline=(off, tmp_path, "second"))
    row = dict(page="a", question="b", answer="c", answer_png="d")
    turns = dict(first=row, second=row)
    assert p.saved(table, turns) == {"first": b"page", "second": b"page"}
    checks[1]["files"]["answer.eqg"] = "different"
    with pytest.raises(AssertionError):
        p.saved(table, turns)
    checks[1]["files"]["answer.eqg"] = "c"
    (tmp_path / "6" / "reading.html").write_bytes(b"edited")
    with pytest.raises(AssertionError):
        p.saved(table, turns)


def test_extra_files_and_links_rejected(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "a").write_bytes(b"ink")
    (folder / "result.json").write_text(json.dumps({}))
    p.verify_files(folder, {"a": p.digest(b"ink")}, exact=True)
    (folder / "b").symlink_to(folder.parent / "private")
    (tmp_path / "private").write_bytes(b"ink")
    with pytest.raises(AssertionError):
        p.verify_files(folder, {"a": p.digest(b"ink")}, exact=True)
    with pytest.raises(AssertionError):
        p.verify_files(folder, {"b": p.digest(b"ink")})
    with pytest.raises(FileExistsError):
        p.release({folder / "a": b"other"})
    assert (folder / "a").read_bytes() == b"ink"
