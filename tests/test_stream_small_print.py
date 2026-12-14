from pathlib import Path
import json

import pytest
import torch

from radial import compact_glyphs as cli, stream_small_print as print_head
from radial import stream_page_fill as fill
from radial.stream_ink_sheet import unpack

EXAMPLES = Path("evidence/stream-v1/page-encoder/impressions/interface/examples")


def test_public_without_name_or_painter(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("Optional module restored")

    monkeypatch.setattr(fill.Restorer, "load", forbidden)
    monkeypatch.setattr(fill.Interpreter, "load", forbidden)
    target = tmp_path / "outputs"
    f = EXAMPLES / "opaque" / "raw.png"
    cmd = cli.parse().parse_args(["--ink", str(f), "--output", str(target), "--packet"])
    report = cli.run(cmd)
    assert report["page"] is None
    assert len(report["physical_addresses"]) == 2
    for k, v in report["views"].items():
        assert "reading" not in v and v["cells"] == 2
        row = target / k
        ink = (row / "ink.png").read_bytes()
        if k == "original":
            assert ink == f.read_bytes()
        assert unpack((row / "answer.html").read_bytes()) == fill.page_of(ink)
    assert json.loads((target / "result.json").read_bytes())["views"] == report["views"]
    with pytest.raises(FileExistsError):
        cli.run(cmd)


def test_invalid_pin_bank_weight_or_file(tmp_path):
    torch.set_num_threads(1)
    with pytest.raises(ValueError):
        print_head.load_printer("9" * 64)
    f = tmp_path / "x"
    f.write_bytes(b"bad")
    with pytest.raises(ValueError):
        print_head.load_printer(bank=f)
    with pytest.raises(ValueError):
        print_head.load_printer(weights=f)
    cmd = cli.parse().parse_args(["--ink", str(f), "--output", str(tmp_path / "answer")])
    with pytest.raises(ValueError):
        cli.run(cmd)
    assert not cmd.output.exists()
    cmd.marker = "?"
    with pytest.raises(ValueError, match="already"):
        cli.run(cmd)
