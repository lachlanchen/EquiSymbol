"""Exercise local files, two-track ranges and the server's shared session boundary."""

import html
import json
from pathlib import Path
import re
import urllib.request
import urllib.error

import pytest
from equisymbol.ink_translation.service import encode
from equisymbol.letter_parts.port import show_pair
from equisymbol.paired_stream import PairedStrip
from equisymbol.studio_ink import cli, server

DATA = Path(__file__).resolve().parents[1] / "evidence/stream-v1/pictured-reading/cli"


def test_actual_request_and_answer_ranges():
    page = (DATA / "input.eqr").read_bytes()
    data = {
        "p": {"kind": "file", "value": encode(page)},
        "mode": "slice",
        "start": 143,
        "end": 153,
    }
    with server.foreground(None) as app:
        with urllib.request.urlopen(app.url, timeout=3) as resp:
            raw = resp.read().decode()
            assert "no-store" in resp.headers["Cache-Control"] and app.key in raw
            options = json.loads(
                html.unescape(re.search('name="options" content="([^"]+)"', raw)[1])
            )
            assert "answer" in options["modes"] and "rows" in options["layouts"]

        def submit(headers):
            request = urllib.request.Request(
                app.url + "/read", json.dumps(data).encode(), headers
            )
            with urllib.request.urlopen(request, timeout=6) as resp:
                return json.loads(resp.read())

        headers = {
            "Content-Type": "application/json",
            "Origin": app.url,
            "X-EquiSymbol": app.key,
        }
        with app.lock:
            with pytest.raises(urllib.error.HTTPError) as e:
                submit(headers)
            assert e.value.code == 409
        actual = submit(headers)["slice"]
        assert (
            actual["text"] == "north gate"
            and len(actual["read_boxes"]) == len(actual["ink_boxes"]) == 10
        )
        assert actual["marks"] != actual["original"]
        assert actual["packet"] == encode(PairedStrip.loads(page).select(143, 153).eqr)
        data["end"] = 143
        assert "error" in submit(headers)
        with pytest.raises(urllib.error.HTTPError) as e:
            submit({"Content-Type": "application/json"})
        assert e.value.code == 403


def test_select_seen_proof_only():
    data = {
        "p": {"kind": "text", "value": "abc"},
        "mode": "slice",
        "start": 0,
        "end": 1,
    }
    with pytest.raises(ValueError):
        server.handle(None, data)
    raw = (DATA / "answer.eqr").read_bytes()
    row = server.view(show_pair(raw, "demo", None))
    assert row["marks"] == row["original"]
    assert row["ink_boxes"] == row["read_boxes"]


def test_file_layers():
    raw = (DATA / "answer.eqr").read_bytes()
    assert server.intake({"kind": "file", "value": encode(raw)}) == raw
    with pytest.raises(ValueError):
        server.intake(
            {
                "kind": "text",
                "value": "xyz",
                "drawings": [{"kind": "text", "value": "bad"}],
            }
        )
    with pytest.raises(ValueError):
        server.intake(
            {
                "kind": "file",
                "value": encode(raw),
                "drawings": [{"kind": "file", "value": encode(raw)}],
            }
        )
    with pytest.raises(ValueError):
        server.intake({"kind": "text", "value": "x" * 81921})


def test_user_commands(tmp_path):
    p, q, s = cli.parse(
        ["--text", "the current bar", "--question-file", "q.eqr", "--temporary"]
    )
    assert (p, q, s.mode, s.temporary) == (
        "the current bar",
        Path("q.eqr"),
        "answer",
        True,
    )
    assert cli.parse(["--file", "ocr.png"])[2].mode == "read"
    for values in (
        ["--temporary"],
        ["--text", "y", "--mode", "answer"],
        ["--file", "a.png", "--drawing", "b.png"],
        ["--port", "-1"],
        ["--text", "y", "--out", str(tmp_path)],
        ["--text", "y", "--temporary"],
    ):
        with pytest.raises(SystemExit):
            cli.parse(values)
