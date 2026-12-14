from types import SimpleNamespace
from hashlib import sha256
import json
import torch
import pytest
from torch import nn

from radial import clarify_glyphs as app, stream_selection_base, stream_printed_fill as cohort
from radial import stream_page_fill as fill
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack
from test_stream_page_fill import picture


@pytest.fixture()
def model():
    torch.set_num_threads(1)
    torch.manual_seed(1296)
    cfg = fill.Configuration(depth=2, channels=16, restore=32, hidden=80, heads=2)
    reader = fill.Restorer(
        nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 128)).eval(),
        fill.Context(cfg).eval(),
        fill.Paint(cfg).eval(),
    )
    x = torch.randint(0, 256, (9, 256), dtype=torch.uint8)
    tiles, _ = cohort.Images.compile(x)
    printer = cohort.Printer(cohort.Sharpen("compact", 9, 3).eval(), tiles)
    return cohort.PairedFill(reader, printer)


@pytest.mark.parametrize("positions", [(), (1, 1), (False,), (-1,), (12,)])
def test_positions_only(model, positions):
    with pytest.raises(ValueError):
        model.render(Folio(tuple(picture(i) for i in range(6))), positions)


def test_source_is_erased_before_any_prediction(model):
    first = Folio(tuple(picture(i) for i in range(10)))
    alt = Folio(tuple(picture(i + 100 if i in (7, 2) else i) for i in range(10)))
    assert first != alt
    x = model.render(first, (7, 2))
    y = model.render(alt, (7, 2))
    assert x == y
    assert x.raw.marks != x.printed.marks
    for i in (x.printed, x.raw):
        assert i.apply(first) == i.apply(alt)
        assert i.apply(first).take((7, 2)) == fill.page_of(i.marks)


@pytest.mark.parametrize("source", ["frames", "sheet", "composed"])
def test_opaque_compare_has_no_lexicon(model, tmp_path, source, monkeypatch):
    def denied(*a, **kw):
        raise AssertionError("Unexpected readback or label access")

    monkeypatch.setattr(stream_selection_base, "lexicon", denied)
    monkeypatch.setattr(fill.Interpreter, "load", denied)
    monkeypatch.setattr(app.PairedFill, "load", lambda *a, **kw: model)
    page = Folio(tuple(picture(i) for i in range(8)))
    app.encode(tmp_path / "source", page)
    opts = dict(
        text=None,
        stream=None,
        scan=None,
        frames=None,
        holes="3,2",
        marker=None,
        illustrated=False,
        composed=False,
        threshold=0.8,
        output=tmp_path / "result",
        release="fixture",
        pictures_only=True,
        device="cpu",
    )
    if source == "sheet":
        opts.update(stream=tmp_path / "source.html")
    if source == "frames":
        opts.update(frames=sorted(tmp_path.glob("source-*.png")))
    if source == "composed":
        opts.update(text="音□文字 and a□letter", holes=None, marker="□", composed=True)
    args = SimpleNamespace(**opts)
    initial, positions = app.receive(None, args)
    rec = app.run(args)
    assert rec["positions"] == positions
    assert set(rec["views"]) == {"raw", "printed"}
    assert not list(args.output.rglob("*.eqg"))
    expected = model.render(initial, positions)
    for key in ("raw", "printed"):
        folder = args.output / key
        view = rec["views"][key]
        assert "reading" not in view
        assert (folder / "ink.png").read_bytes() == getattr(expected, key).marks
        got = unpack((folder / "answer.html").read_bytes())
        assert view["visual"] == got.fingerprint
        assert got == getattr(expected, key).apply(initial)
        for j, g in enumerate(initial.cells):
            if j not in positions:
                assert g == got.cells[j]
    with pytest.raises(FileExistsError):
        app.run(args)


@pytest.mark.parametrize(
    "learned,eligible,useful,short",
    [
        (None, True, True, True),
        ("compact", True, False, True),
        ("compact", True, True, False),
        ("dense", False, True, False),
    ],
)
def test_ineligible_release_does_not_load(tmp_path, learned, eligible, useful, short):
    dest = tmp_path / cohort.RECORDS
    dest.mkdir(parents=True)
    data = json.dumps(
        dict(
            criteria=dict(
                eligible=eligible,
                learned=learned,
                competitive=short,
                useful={"compact": useful, "dense": useful},
            )
        )
    ).encode()
    (dest / "result.json").write_bytes(data)
    with pytest.raises(ValueError, match="did not authorize"):
        cohort.load_printer(sha256(data).hexdigest(), root=tmp_path)
