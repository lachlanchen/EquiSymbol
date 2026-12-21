"""Inspect the bilingual station and street signs under the exact user interface."""

import sys
from time import perf_counter
import numpy as np
from PIL import Image
from io import BytesIO
from research.visual_dialogue import common as c
from research.answer_region import writer, study as old, product as previous
from equisymbol import quote_print as api
from equisymbol.visual_dialogue import reading, ink
from radial.ilm.tokens import Pieces
from . import study as s, source

HOME = s.W / "display"
EXAMPLES = s.A / "examples"
NOTE = "afe6b9046dac111a5e8f14c7808344daf12850f746d074b282d37c2623ab08e2"


def acquire(pin):
    plan = c.read(s.A / "examples.json", pin)
    c.check(s.A / "examples.md", NOTE)
    if len(plan["examples"]) != 24:
        raise ValueError("Changed requests")
    return plan, {
        k: c.check(s.A / "sources" / (k + ".jpg"), v["sha256"])
        for k, v in plan["images"].items()
    }


def validate(where, record):
    for name, pin in record["files"].items():
        c.check(where / name, pin)
    a = previous.receive(where / "answer.eqg")
    b = previous.receive(where / "decisions.eqg")
    if (
        a.ink.fingerprint != record["answer"]["visible"]
        or b.ink.fingerprint != record["answer"]["raw"]
    ):
        raise ValueError("Answer pixels do not match")
    img = previous.receive(where / "word.eqg")
    if len(img.ink.cells) != 1:
        raise ValueError("Need one word")
    v = img.ink.cells[0]
    box = record["selection"]["box"]
    with Image.open(where / "word.png") as crop, Image.open(where / "page.png") as orig:
        if ink.visual_hash(orig) != record["selection"]["source"]:
            raise ValueError("Changed page")
        np.testing.assert_array_equal(v.pixels(), np.asarray(crop.convert("RGBA")))
        np.testing.assert_array_equal(
            v.pixels(), np.asarray(orig.crop(box).convert("RGBA"))
        )
    if v.digest != record["selection"]["mark"]:
        raise ValueError("Changed fingerprint")


def show(reader, plan, src):
    api_reader = api.Reader(reader)
    shown = {}
    files = {}

    def run(key, ask, pic, expected=None, publish=True, **kwargs):
        t = perf_counter()
        answer = api_reader.ask(ask, page=pic, **kwargs)
        elapsed = perf_counter() - t
        folder = HOME / key
        meta = answer.save(folder)
        validate(folder, meta)
        keep = ["word.eqg", "word.png", "answer.png", "answer.eqg", "question.png"]
        if key == "mercer":
            keep += ["question/glyphs.eqg"]
        if publish:
            for rel in keep:
                f = c.check(folder / rel, meta["files"][rel])
                dest = EXAMPLES / key / rel
                if dest.exists():
                    c.check(dest, meta["files"][rel])
                else:
                    c.install(dest, lambda stream: stream.write(f.read_bytes()))
                files[str(dest)] = c.sha(dest)
                dest.chmod(0o644)
        fields = meta["selection"]
        text = meta["text"]
        correct = (
            None
            if expected is None
            else bool(
                meta["stop"] in c.STOP
                and text
                and source.text(text) == source.text(expected)
            )
        )
        shown[key] = dict(
            box=fields["box"],
            mark=fields["mark"],
            source=fields["source"],
            seconds=elapsed,
            query=meta["files"]["question.png"],
            reply=meta["answer"],
            correct=correct,
        )
        return answer

    for q in plan["examples"]:
        run(q["key"], q["ask"], src[q["image"]].read_bytes(), q["target"])
    img = src["mercer"].read_bytes()
    q = plan["examples"][0]
    first = HOME / q["key"]
    run(
        "glyphs",
        reading.opaque((first / "question/glyphs.eqg").read_bytes()),
        img,
        publish=False,
        phrase=False,
    )
    run(
        "image", (first / "question.png").read_bytes(), img, publish=False, phrase=False
    )
    ids = reader.proc.tokenizer.encode(q["ask"], add_special_tokens=False)
    run("tokens", Pieces.partner(ids), img, publish=False)
    run("typed", q["ask"], img, publish=False, typed=True)
    run(
        "again",
        "What word do you see?",
        reading.opaque((first / "word.eqg").read_bytes()),
        q["target"],
    )
    agreement = {}
    for key in ("glyphs", "image", "tokens", "typed"):
        agreement[key] = {
            field: shown[key][field] == shown[q["key"]][field]
            for field in ("query", "mark", "box", "source", "reply")
        }
    with Image.open(BytesIO((first / "word.png").read_bytes())) as x:
        if shown["again"]["source"] != ink.visual_hash(x):
            raise ValueError("Unexpected word packet as input")
    return shown, agreement, files


def main(pin, examples):
    begin = s.start("product", True)
    ref = s.read("recount", pin)
    if not ref["passed"]:
        raise ValueError("Recount required")
    plan, images = acquire(examples)
    bound = s.bind(
        "product",
        s.path("fit"),
        s.path("recount"),
        s.A / "examples.json",
        s.A / "examples.md",
        s.weight("distribution"),
        *images.values(),
        s.M / "print_location.py",
        *old.NET,
        old.R / "product.py",
        old.R / "writer.py",
        "equisymbol/quote_print.py",
        "equisymbol/answer_with_region.py",
        "equisymbol/visible_reply.py",
        api.PRIOR,
    )
    gpu = {}
    with writer.opened(gpu, s.INK) as reader:
        rows, parity, files = show(reader, plan, images)
    c.verify(files)
    totals = {
        k: sum(
            int(v["correct"]) for name, v in rows.items() if name.startswith(k + "-")
        )
        for k in ("zh", "en")
    }
    s.release(
        "product",
        begin,
        bound,
        recount=pin,
        examples=examples,
        gpu=gpu,
        items=rows,
        agreement=parity,
        station_letters=totals,
        files=files,
        reads=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
