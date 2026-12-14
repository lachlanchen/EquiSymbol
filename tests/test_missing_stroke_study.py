"""Exercise the actual score/return boundary on invented ink, without any character key."""

from pathlib import Path
import pytest

from radial.stream_folio import Folio, Glyph
from radial.stream_lost_signs import Proposal
from research import emit_missing_strokes as stage
from research import return_missing_strokes as policy
from research import grade_missing_strokes as result
from research.stream_legend import sha, read
from research.stream_exam_kit import load_rows


def marks(n, shade):
    return Folio(
        tuple(Glyph(2, 1, i.to_bytes(4, "little") + bytes([1, 2, shade, 111])) for i in range(n))
    )


def test_dry_integrated(monkeypatch, tmp_path):
    query = {v: marks(2257, h) for h, v in enumerate(stage.VIEWS)}
    bank = marks(801, 27)
    rows = tuple(
        Proposal(i % 801, 0.98 if i < 801 else 0.41, 0.3 if i < 801 else 0.02) for i in range(2257)
    )

    def sign(cg, start):
        return {"swap_bytes": 0, "seconds": 0}

    for module in (policy, result):
        monkeypatch.setattr(module, "cpu", lambda: None)
        monkeypatch.setattr(module, "receipt", sign)
    for module, name, dest in [
        (policy, "FILES", "errors"),
        (policy, "FREEZE", "in.json"),
        (result, "OUT", "out.jsonl.gz"),
        (result, "RELEASE", "out.json"),
    ]:
        monkeypatch.setattr(module, name, tmp_path / dest)

    def image_data(pin):
        assert pin == "fixture"
        return bank, query, {a: dict.fromkeys(stage.VIEWS, rows) for a in stage.EYES}

    monkeypatch.setattr(stage, "paired", image_data)
    policy.main("fixture")
    pin = sha(policy.FREEZE)
    img = policy.FILES / "small-ratio-2-light.zip"
    packet = policy.FILES / "small-ratio-2-original.bin"
    data = packet.read_bytes()
    packet.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(AssertionError):
        result.main(pin)
    packet.write_bytes(data)
    original = img.read_bytes()
    img.write_bytes(original[:-1])
    with pytest.raises(ValueError):
        result.main(pin)
    img.write_bytes(original)
    result.main(pin)
    check = read(result.RELEASE)
    assert check["all_bounds_observed"] and not check["competitive"]
    assert check["passed"]["small"]["passed"]
    for table in check["methods"].values():
        assert table["forced"]["missing"]["any_wrong"] == 648
        for panel in tuple(k for k in table if k != "forced"):
            assert table[panel]["present"]["both_hit"] == 801
            assert table[panel]["missing"]["both_keep"] == 648
    items = list(load_rows(result.OUT, check["row_sha256"]))
    assert len(items) == 2257
    assert sum(r["group"] == "calibration" for r in items) == 808
    assert len(list(Path(policy.FILES).glob("*.bin"))) == 42
    assert len(list(Path(policy.FILES).glob("*.zip"))) == 42


def test_cutoff_decisions():
    p = dict(any_wrong=8, both_hit=641, n=801)
    m = dict(any_wrong=12, n=648)
    assert result.decision(p, m)["passed"]
    for k, v in (("any_wrong", 9), ("both_hit", 640)):
        assert not result.decision(p | {k: v}, m)["passed"]
    assert not result.decision(p, m | {"any_wrong": 13})["passed"]
    assert sum(len(x) for x in result.masks().values()) == 2257
