"""A synthetic paragraph tests packet integrity, both visible paths and the reducer."""

from collections import Counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from torch import nn
from radial import fill_glyphs as cli, stream_page_fill as module
from radial.stream_ink_sheet import unpack
from research import (
    emit_stream_page_fill as emit,
    replay_stream_page_fill as grade,
    reserve_stream_page_fill as source,
)


def standins():
    cfg = module.Configuration(depth=1, channels=8, restore=24, hidden=48, heads=2)
    camera = nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 128)).eval()
    draw = module.Restorer(camera, module.Context(cfg).eval(), module.Paint(cfg).eval(), "TEST")
    head = module.Interpreter(module.Names().eval(), "TEST")
    return draw, head


def test_end_to_end_checks(tmp_path, monkeypatch):
    painter, head = standins()
    text = "A pretty coastal town on the Rhine. " * 6
    shaped = source.Shaper()(text)
    tag = "ab" * 32
    masked = source.sample(shaped, tag)
    assert len(masked["composed"]) == 16
    assert sum(source.STEPS) == 16
    codec, joint = source.source.lexicon()
    mask = tuple(masked["composed"])
    page = shaped.cells
    address = tmp_path / "source.zip"
    frame = page.framed(columns=32)
    with ZipFile(address, "w") as z:
        z.writestr("p.png", frame)
    monkeypatch.setattr(source, "PACKET", address)
    photo = dict(file="p.png", sha256=source.h(frame), cells=len(page), fingerprint=page.fingerprint)
    roster = [dict(holes=masked, images={"composed": photo})]
    with ZipFile(tmp_path / "out.zip", "w") as out:
        result = emit.execute(page, mask, painter, head, joint, out, "0/composed", Counter())
    row = dict(index=0, view="composed", **result)
    report = grade.check(tmp_path / "out.zip", head, roster, [row], joint)
    assert report["pages"] == 1 and report["replaced"] == 16 and report["retained"] == len(page) - 16
    assert report["stamps"] == 64
    row["control"]["packet"] = "!"
    with pytest.raises(AssertionError):
        grade.check(tmp_path / "out.zip", head, roster, [row], joint)


def test_pairs():
    actual = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:16]
    row = dict(
        calls={
            mode: dict(scalar=list(map(ord, actual if mode in ("hidden", "visible") else "H" * 16)))
            for mode in emit.ARMS
        }
    )
    hits, groups, counts = grade.grade([actual] * 2, [row, row])
    info = grade.summary(hits, groups, counts)
    assert info["intervals"] == 16 and info["by_length"] == {"1": 8, "2": 4, "4": 4}
    assert info["methods"]["hidden"]["whole"] == 16
    assert info["methods"]["paper"]["characters"] == 2
    dist = grade.paired(groups, np.array(["library", "minimind"]), draws=100)
    assert dist["paper"]["lower"] == dist["paper"]["upper"] == dist["paper"]["difference"]


def test_cli_partitions(tmp_path, monkeypatch):
    original = "甲□文，人□。"
    draw, head = standins()
    monkeypatch.setattr(module.Restorer, "load", lambda *args, **kwargs: draw)
    monkeypatch.setattr(module.Interpreter, "load", lambda *args, **kwargs: head)
    opts = SimpleNamespace(
        text=original,
        marker="□",
        output=tmp_path / "draft",
        composed=True,
        holes=None,
        threshold=0.0,
        replay="TEST",
        weights=None,
        illustrated=False,
        scan=None,
        device="cpu",
        read_sheet=None,
        pictures_only=False,
    )
    record = cli.run(opts)
    assert record["marks"] == 2
    assert record["reading"]["input_sha256"] == source.sha(opts.output / "ink.png")
    assert unpack((opts.output / "answer.html").read_bytes()).fingerprint == record["visual"]
    with pytest.raises(FileExistsError):
        cli.run(opts)

    def unexpected(*args, **kwargs):
        raise AssertionError("Unneeded module loaded")

    monkeypatch.setattr(module.Interpreter, "load", unexpected)
    out = tmp_path / "bare"
    only = cli.run(SimpleNamespace(**(vars(opts) | dict(pictures_only=True, output=out))))
    assert "reading" not in only and not (out / "answer.eqg").exists()
    assert (out / "ink.png").read_bytes() == (opts.output / "ink.png").read_bytes()
    monkeypatch.setattr(module.Interpreter, "load", lambda *args, **kwargs: head)
    monkeypatch.setattr(module.Restorer, "load", unexpected)
    a = SimpleNamespace(
        **(
            vars(opts)
            | dict(
                output=tmp_path / "decoder",
                marker=None,
                composed=False,
                text=None,
                read_sheet=out / "ink.png",
            )
        )
    )
    readback = cli.run(a)
    assert readback["reading"] == record["reading"]
    assert not (tmp_path / "decoder/answer.eqg").exists()
