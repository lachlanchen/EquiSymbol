"""Exercise the real input, glyph transport and citation paths without fitted answers."""

import json

from PIL import Image
import pytest

from equisymbol import write_tied as w
from equisymbol.pipeline import Response
from equisymbol.vision import VisualInput
from radial.ilm.language import Lens, Reply
from radial.ilm.tokens import vocabulary, Pieces
from radial.stream_folio import Folio, Glyph
from radial.stream_written_page import Reading


def opts(tmp, *spec):
    return w.parser().parse_args(["--sha256", "0" * 64, "--output", str(tmp / "result"), *spec])


def test_a_single_working_field_from_alternating_sources(tmp_path):
    stream = VisualInput(match=False)
    text = "纸 Ink"
    ids = list(vocabulary().encode(text))
    packet = tmp_path / "code.walsh"
    packet.write_bytes(w.codes.encode(ids))
    literal = stream.prepare(text)
    pages = w.Pages()
    field = w.deposit(pages, "question", literal.working.visual)
    for name, data in pages.files.items():
        (tmp_path / name).write_bytes(data)
    items = [
        "--question",
        text,
        "--question-tokens",
        json.dumps(ids),
        "--question-walsh",
        str(packet),
        "--question-ink",
        str(tmp_path / field["ink"]),
        "--question-frames",
        json.dumps([str(tmp_path / p) for p in field["frames"]]),
    ]
    result = w.prepare(stream, opts(tmp_path, *items))
    assert result["question"].working.cells == literal.working.cells * 5
    assert all(v is None for v in result["question"].working.projection.cells)


def lifted(scene, *, spell=True):
    y = scene.working.visual
    n = len(y)
    trace = dict(
        events=[{"width": n}], lookup=None, boundaries={"format": "ink-events/1", "events": [n]}
    )
    if spell:
        trace["reading"] = Reading((None,) * n, (None,) * n, ("original",) * n)
    marks = tuple(dict(step=0, action="lift", field="question", position=j) for j in range(n))
    return Response(scene, None, Reply(y, Lens((None,) * n), "eos", marks, trace=trace))


def test_exact_evidence_unknown_original_and_edit(tmp_path):
    stream = VisualInput(match=False)
    raw = Image.new("RGBA", (19, 17), (94, 23, 255, 88))
    raw.putpixel((3, 6), (255, 44, 22, 71))
    raw.save(tmp_path / "mark.png")
    flag = "question.0=@" + str(tmp_path / "mark.png")
    args = opts(tmp_path, "--question", "Xin", "--replace", flag)
    fields = w.prepare(stream, args)
    scene = fields["question"]
    assert scene.original.cells[0] != scene.working.cells[0] == Glyph.from_image(raw).anonymous()
    pages = w.Pages()
    r = w.archive(pages, fields, lifted(scene), walsh=True)
    assert r["spelling"]["holes"] == (0,) and not r["spelling"]["tokens"]
    assert r["spelling"]["field"] is None and "answer.walsh" not in pages.files
    assert w.unpack(pages.files["answer.html"]) == scene.working.visual
    assert w.unpack(pages.files["evidence.html"]) == scene.original.visual
    assert r["citations"][0]["address"]["position"] == 0
    assert r["citations"][0]["observed"] == scene.original.cells[0].digest
    assert r["citations"][0]["emitted"] == scene.working.cells[0].digest
    pages.commit(args.output, r)
    h = w.History.load(args.output)
    assert h.visual == scene.working.visual and h.events == (len(scene),)
    assert not h.through(0).visual.cells and h.through(1) == h
    assert (
        w.prepare(
            stream,
            opts(tmp_path, "--question", "t", "--history", str(args.output), "--replace", "history.0=X"),
        )["history"].visual
        == scene.original.visual
    )
    with pytest.raises(FileExistsError):
        pages.commit(args.output, r)


def test_only_a_complete_projection_makes_an_invertible_packet(tmp_path):
    net = VisualInput(match=False)
    args = opts(tmp_path, "--question", "Bonjour")
    fields = w.prepare(net, args)
    reply = lifted(fields["question"])
    pages = w.Pages()
    report = w.archive(pages, fields, reply, spell=True, walsh=True)
    code = pages.files[report["spelling"]["field"]]
    assert Pieces.native(w.codes.decode(code).ids).text == "Bonjour"
    blind = w.Pages()
    only = w.archive(blind, fields, lifted(fields["question"], spell=False), spell=False)
    assert "spelling" not in only
    assert blind.files["answer.html"] == pages.files["answer.html"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--replace", "question.8=Q"],
        ["--replace", "question.1=a", "--replace", "question.1=b"],
        ["--replace", "source.3=字"],
        ["--through", "0"],
        ["--codes", "--pictures-only"],
        ["--maximum", "0"],
    ],
)
def test_refuse_invalid_interventions(tmp_path, extra):
    with pytest.raises(ValueError):
        w.prepare(VisualInput(match=False), opts(tmp_path, "--question", "ink", *extra))


def test_failed_stop_and_empty_output_remain_visible(tmp_path):
    fields = w.prepare(VisualInput(match=False), opts(tmp_path, "--question", "x"))
    control = Reply(
        Folio(()),
        Lens(()),
        "limit",
        (),
        trace=dict(
            events=[],
            lookup=None,
            boundaries=dict(format="ink-events/1", events=[]),
            reading=Reading((), (), ()),
        ),
    )
    p = w.Pages()
    r = w.archive(p, fields, Response(fields["question"], None, control), walsh=True)
    assert not r["answer"]["count"] and r["stop"] == "limit" and "answer.html" not in p.files
    assert r["spelling"]["tokens"] is None
