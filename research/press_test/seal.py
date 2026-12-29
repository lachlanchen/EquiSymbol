"""Invert returned packets and check source addresses before opening the annotation table."""

from collections import Counter
from io import BytesIO
import json
import sys

from PIL import Image
from radial.stream_folio import Folio
from radial.ilm.tokens import lexicon
from equisymbol import leaf
from equisymbol.reading_on import quote
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from equisymbol.language import Source

from . import study as s, native, write
from .study import c


def originals(pin):
    compared = s.read("write", pin)
    measured = s.read("native", compared["native"])
    assert compared["reservation"] == measured["reservation"]
    data, pages = s.inputs(measured["reservation"])
    ledgers = {m: measured for m in measured["models"]}
    ledgers[write.NAME] = compared
    return compared, measured, data, pages, ledgers


def equal(a, b):
    return (
        a.size == b.size and a.convert("RGBA").tobytes() == b.convert("RGBA").tobytes()
    )


def open_image(raw):
    with Image.open(BytesIO(raw)) as img:
        return img.copy()


def stream(raw):
    item = Carrier.receive(lexicon(), raw)
    assert not item.corrections
    return item


def output(files, called):
    result = stream(files["answer.eqg"])
    assert result.ink == print_run.recover(
        open_image(files["answer.png"]), called["answer_boxes"]
    )
    return result


def joined(files, asked, called, raw, route):
    record = json.loads(files["reading.json"])
    assert record["hashes"] == called["hashes"] and record["status"] == called["status"]
    page = open_image(files["source.png"])
    if isinstance(raw, Image.Image):
        assert equal(page, raw)
    elif route == "transfer":
        assert equal(page, leaf.surface(raw, True).picture)
    else:
        field, label = quote.print_field(raw)
        assert equal(page, field.picture)
        assert field.ink == stream(files["source.eqg"]).ink
    prompt = open_image(files["question.png"])
    if route == "transfer":
        assert equal(prompt, leaf.surface(asked, True).picture)
        assert record["decision"]["passage"] == called["source"]
    else:
        question, _ = quote.print_field(asked, question=True)
        assert equal(prompt, question.picture)
        assert record["fields"]["source"]["boxes"] == called["source"]
    if called["source"]:
        actual = stream(files["source.eqg"]).ink
        assert actual == print_run.recover(page, called["source"])
    if called["complete"]:
        lo, hi = called["interval"]
        assert called["boxes"] == called["source"][lo:hi] == record["boxes"]
        assert 0 <= lo < hi <= len(called["source"])
        packet = output(files, called)
        assert packet.ink == print_run.recover(page, called["boxes"])
        assert packet.ink == Folio(actual.cells[lo:hi])
        if called["text"] is not None:
            assert route == "navigate" and isinstance(raw, str)
            assert raw[lo:hi] == called["text"]


def companion(files, asked, called, raw):
    record = json.loads(files["reading.json"])
    assert record["files"] == called["hashes"] and record["path"] == "vision"
    body = record["answer"]
    assert body["stop"] == called["stop"] and body["valid"] == called["complete"]
    assert body["text"] == called["text"]
    shown = output(files, called)
    assert shown.ink.fingerprint == body["visible"]
    assert (
        "".join(ch if ch is not None else "\ufffc" for ch in shown.characters)
        == called["readback"]
    )
    marks = stream(files["decisions.eqg"]).ink
    assert len(marks) == body["shapes"] and marks.fingerprint == body["raw"]
    for key in ("question", "page"):
        prefix = "source/" + key + "/"
        wire = {k[len(prefix) :]: v for k, v in files.items() if k.startswith(prefix)}
        img = Source(wire).image
        if key == "question":
            assert equal(img, write.language.see(c.COPY["zh"] + asked).image)
        else:
            assert equal(img, raw)


def verify(route, forms, ledger, data, pages):
    results = s.records(ledger, route + ".gz")
    index = iter(results)
    status = Counter()
    stored = set()
    with s.archive(ledger, route + ".zip") as z, s.archive(data, "media.zip") as images:
        for pg in pages:
            for q in pg["questions"]:
                for form in forms:
                    called = next(index)
                    assert (
                        called["id"],
                        called["question"],
                        called["route"],
                        called["form"],
                    ) == (pg["id"], q["id"], route, form)
                    status[called["status"]] += 1
                    files = {k: s.take(z, v) for k, v in called["files"].items()}
                    stored.update(called["files"].values())
                    if not files:
                        assert (
                            not called["complete"]
                            and called["stop"] == "reject"
                            and called["error"]
                        )
                        continue
                    assert called["hashes"] == {
                        k: v for k, v in called["files"].items() if k != "reading.json"
                    }
                    raw = s.payload(images, pg, form)
                    if route == write.NAME:
                        companion(files, q["q"], called, raw)
                    else:
                        joined(files, q["q"], called, raw, route)
        assert (
            next(index, None) is None
            and len(stored) == len(z.namelist())
            and stored == set(z.namelist())
        )
    return dict(
        calls=len(results),
        accepted=sum(r["complete"] for r in results),
        files=ledger["files"],
        unique=len(stored),
        statuses=status,
    )


def main(pin):
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        s.path("write"),
        s.path("native"),
        s.path("reservation"),
    )
    compared, measured, data, pages, ledgers = originals(pin)
    checks = {
        route: verify(
            route,
            write.FORMS if route == write.NAME else native.FORMS[route],
            ledger,
            data,
            pages,
        )
        for route, ledger in ledgers.items()
    }
    calls = sum(x["calls"] for x in checks.values())
    assert calls == measured["calls"] + compared["run"]["calls"]
    s.done(
        "seal",
        t,
        b,
        reservation=measured["reservation"],
        write=pin,
        native=compared["native"],
        checks=checks,
        calls=calls,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
