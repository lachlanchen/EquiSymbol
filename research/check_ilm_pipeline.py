"""Check the shared visual interface against its individual models, on one CPU."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

import torch
from PIL import Image, ImageDraw, ImageFont

from equisymbol import Pieces, Glyph, Folio, Copy
from equisymbol.desk import Desk
from equisymbol.edition import attach
from equisymbol.feedback import readback
from equisymbol.library import Dictionary
from equisymbol.pipeline import Pipeline, Response, LAYERS
from equisymbol.vision import VisualInput, PREDICT
from radial.ilm.tokens import vocabulary
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_scroll import Address

from .check_ilm_sixth import Q
from .emit_stream_inline import cpu, receipt

HOME = Path("evidence/stream-v1/ilm/distribution/readers/documents/alphabet/relations/desk/pipeline/")
PRIVATE = Path(".local/stream-v1/ilm/pipeline/").parent
INDEX = (
    Path("models/glyph-stream/lines/press-f32.safetensors"),
    "8be5dc237eea94e1f040bf3145e1d69a87fc3899a59433844cd68e88d3a00854",
)
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
PASSAGE = "Paris is the capital of France. Rome is the capital of Italy."
ASK = "What is the capital of France?"
TRANSLATE = "Translate into English.\n这是一张图片。"


def dig(data):
    return sha256(data).hexdigest()


def dump(obj):
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False, default=lambda x: x.item())
        + "\n"
    ).encode()


def frozen(path):
    with Path(path).open("rb") as src:
        h = sha256()
        for b in iter(lambda: src.read(262144), b""):
            h.update(b)
        return h.hexdigest()


def print_it(s):
    face = ImageFont.truetype(str(FONT), size=26)
    a, b, c, d = face.getbbox(s)
    im = Image.new("RGB", (c - a + 36, d - b + 36), "white")
    ImageDraw.Draw(im).text((18 - a, 18 - b), s, fill="black", font=face)
    return im


def expect_failure(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("Invalid address accepted")


def same_reply(a, b):
    for name in ("visual", "stop", "copy", "origin", "projection", "corrections"):
        assert getattr(a, name) == getattr(b, name), name
    if isinstance(a.trace, dict):
        for key in ("events", "boundaries"):
            assert a.trace[key] == b.trace[key]
    if len(a.visual):
        assert a.sheet() == b.sheet()


def archive(folder, name, answer):
    r = answer.reply
    assert r and len(r.visual)
    target = folder / name
    target.mkdir()
    answer_files = {"emission.html": r.sheet(), "original.html": sheet(answer.evidence)}
    if answer.visit:
        _, files = answer.visit.bundle()
        answer_files.update(files)
    for key, value in answer_files.items():
        assert Path(key).name == key
        (target / key).write_bytes(value)
    assert unpack(answer_files["emission.html"]) == answer.visual
    assert unpack(answer_files["original.html"]) == answer.evidence
    address = []
    for i, (cell, c) in enumerate(zip(r.visual.cells, answer.citations, strict=True)):
        assert c.emitted == cell and c.observed == answer.evidence.cells[i]
        current = answer.locate(i)
        if c.field in ("source", "question"):
            s = getattr(answer, c.field)
            assert current["position"] == c.position
            assert s.original.cells[c.position] == c.observed and s.working.cells[c.position] == cell
            if c.action == "lift":
                pos = r.origin[i]["position"]
                if answer.visit is None:
                    assert r.origin[i]["field"] == c.field and pos == c.position
                else:
                    assert r.origin[i]["field"] == "question"
                    assert pos == c.position + (0 if c.field == "source" else len(answer.source) + 2)
        else:
            assert not c.changed and current is None
        address.append(dict(c.record(), location=current))
    events = {} if not isinstance(r.trace, dict) else {k: r.trace[k] for k in ("events", "boundaries")}
    record = dict(
        ordered=r.origin,
        citations=address,
        events=events,
        stop=r.stop,
        raw=None if r.copy is None else r.copy.packet.hex(),
    )
    (target / "record.json").write_bytes(dump(record))
    return dict(
        length=len(r.visual),
        stop=r.stop,
        ink=r.visual.fingerprint,
        evidence=answer.evidence.fingerprint,
        citations=dig(dump(address)),
        events=dig(dump(events)),
        unassigned=len(answer.spelling().holes),
        actions=dict(Counter(c.action for c in answer.citations)),
        changed=sum(c.changed for c in answer.citations),
        boxes=sum("box" in (t["location"] or {}) for t in address),
        raw=dig(dump(record)),
        files={p.name: frozen(p) for p in sorted(target.iterdir())},
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and frozen(HOME / "validation.md") == pin
    out = HOME / "result.json"
    if out.exists():
        raise FileExistsError("Terminal interface replay already exists")
    work = PRIVATE / "pipeline" / Path(cg).name
    work.mkdir(exist_ok=True, parents=True)
    import tempfile

    folder = Path(tempfile.mkdtemp(dir=work))
    weights = PRIVATE / "redraw"
    layer = VisualInput(index=INDEX)
    release = {}
    with Dictionary(PRIVATE / "collection") as books:
        pipe = Pipeline(writer=weights, pages=books, layer=layer)
        controls = Desk(books, writer=weights)
        s = pipe.prepare(Q)
        (folder / "mountain.html").write_bytes(sheet(s.working.visual))
        words = Pieces.native(vocabulary().encode(Q))
        pathways = {"typed": Q, "tokens": words, "ink": unpack((folder / "mountain.html").read_bytes())}
        for correction in ("full", "small"):
            if correction == "small":
                controls.model.pen = attach(controls.model.pen.parent, *LAYERS[correction])
                from copy import copy

                twin = copy(pipe)
                twin.correction = correction
                del twin._illustrated
            else:
                twin = pipe
            base = controls.ask(Q)
            assert base.subject == pipe.prepare("山").working.visual and base.answer
            group = {}
            for tag, v in pathways.items():
                r = twin.consult(v)
                assert r.question.working.visual == s.working.visual
                assert r.visit.subject == base.subject == r.visit.observed
                assert (
                    r.visit.page == base.page
                    and r.visit.query.visit.reference == base.query.visit.reference
                )
                assert r.visit.query.visit.prompt(
                    twin.model.stream("\n\n").visual
                ) == base.query.visit.prompt(controls.model.stream("\n\n").visual)
                same_reply(r.reply, base.answer)
                group[tag] = archive(folder, correction + "-" + tag, r)
            release[correction] = dict(
                paths=group,
                identity=base.query.visit.entry.identity,
                selected=base.subject.fingerprint,
                page=base.page.fingerprint,
                pieces=len(words.parts),
            )
        from radial.ilm.library import Library

        missing = Pipeline(layer=layer)
        missing._selector = Library(pipe._selector.pointer, lambda _: None, model=pipe.model)
        missing.writer = weights
        absent = missing.consult(s)
        assert (
            absent.visit.subject == base.subject and absent.reply is None and absent.status == "absent"
        )
        release["unavailable"] = absent.status
    print("Verified book, token, anonymous and absent cases", flush=True)
    page = pipe.prepare(PASSAGE)
    question = pipe.prepare(ASK)
    edited = page.replace(0, pipe.prepare("L").working.cells[0])
    a, b = print_it(ASK), print_it(PASSAGE)
    a.save(folder / "question.png")
    b.save(folder / "passage.png")
    printed_q, printed_p = pipe.prepare(a), pipe.prepare(b)
    release["images"] = {
        k: dict(
            png=frozen(folder / (k + ".png")),
            n=len(p),
            raw=p.original.fingerprint,
            working=p.working.fingerprint,
        )
        for k, p in (("question", printed_q), ("passage", printed_p))
    }
    for tag, q, p in (
        ("text", question, page),
        ("edited", question, edited),
        ("printed", printed_q, printed_p),
    ):
        a = pipe.read(q, p)
        direct = pipe.model.read(q.working, p.working)
        same_reply(a.reply, direct)
        assert p.restore(a.reply).visual == a.evidence
        if tag == "printed":
            assert all("box" in a.locate(i) for i in range(len(a.citations)))
        release[tag] = archive(folder, tag, a)
        release[tag]["spelling"] = a.spelling().text
    one = pipe.inspect(question, page, [0])
    two = pipe.inspect(question, edited, [0])
    assert one.reference is two.reference is None
    revealed = pipe.inspect(question, page, [0], reveal=True)
    changed = pipe.inspect(question, edited, [0], reveal=True)
    for field in ("prediction", "erased"):
        for y in (two, revealed, changed):
            assert torch.equal(getattr(one, field).values, getattr(y, field).values)
    assert not torch.equal(revealed.reference.values, changed.reference.values)
    tensors = {
        k: t.detach().cpu().float()
        for k, t in dict(
            prediction=one.prediction.values,
            erased=one.erased.values,
            original=revealed.reference.values,
            replaced=changed.reference.values,
        ).items()
    }
    from safetensors.torch import save_file

    save_file(tensors, str(folder / "prediction.safetensors"))
    release["masked"] = dict(
        digests={k: dig(t.numpy().tobytes()) for k, t in tensors.items()},
        shape=list(one.prediction.values.shape),
        positions=one.prediction.positions,
        difference=float(one.difference.norm()),
        delta=float((tensors["original"] - tensors["replaced"]).norm()),
    )
    ink = pipe.prepare(TRANSLATE).working.visual
    (folder / "translate.html").write_bytes(sheet(ink))
    typed = pipe.write(TRANSLATE)
    stored = pipe.write(unpack((folder / "translate.html").read_bytes()))
    same_reply(typed.reply, stored.reply)
    same_reply(typed.reply, pipe.model.write(TRANSLATE))
    for k, r in (("translate", typed), ("stored", stored)):
        release[k] = archive(folder, k, r)
    release["reading"] = readback(typed.reply, minimum=0)
    shape = Glyph.from_image(Image.new("RGB", (7, 9), (1, 77, 170)))
    mixed = pipe.prepare(Pieces.native(vocabulary().encode("An ")), shape, Folio(ink.cells[-1:]))
    i = 3
    selected = Copy(mixed.working.fingerprint, Address(i, 1).pack(), Folio((shape,)).fingerprint)
    opaque = Response(question, mixed, selected.apply(mixed.working))
    assert opaque.evidence.cells == (shape,) and opaque.spelling().holes == (0,)
    release["unnamed"] = archive(folder, "unnamed", opaque)
    expect_failure(lambda: Response(question, page, opaque.reply))
    wrong = replace(
        opaque.reply, copy=None, origin=(dict(action="lift", field="source", position=len(mixed)),)
    )
    expect_failure(lambda: Response(question, mixed, wrong))
    expect_failure(
        lambda: Response(
            question, mixed, replace(wrong, origin=(dict(action="lift", field="source", position=0),))
        )
    )
    release["rejected"] = 3
    paths = [
        Path(__file__).relative_to(Path.cwd()),
        Path("research/check_ilm_sixth.py"),
        Path("research/emit_stream_inline.py"),
        HOME / "validation.md",
        *sorted(Path("equisymbol").glob("*.py")),
        *sorted(Path("radial/ilm").glob("*.py")),
        *(v[0].relative_to(Path.cwd()) for v in [PREDICT, *LAYERS.values()]),
        INDEX[0],
    ]
    artifact = dict(
        protocol=pin,
        checks=release,
        writer={p.name: frozen(p) for p in sorted(weights.glob("*.safetensors"))},
        font=dict(file=FONT.name, sha256=frozen(FONT)),
        files={str(p): frozen(p) for p in paths},
        private={
            str(p.relative_to(folder)): frozen(p) for p in sorted(folder.rglob("*")) if p.is_file()
        },
        cost=receipt(cg, start),
    )
    with out.open("xb") as dst:
        dst.write(dump(artifact))
    print(frozen(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
