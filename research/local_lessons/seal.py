"""Rebuild each response, including all decision boundaries and displayed cells."""

from collections import Counter
import sys
from PIL import Image
from radial.stream_folio import Folio
from equisymbol import language
from equisymbol.visual_dialogue import surface, reading, reading_edition, reading_field
from . import study as s
from .study import c


def replay(row, files):
    tape = reading.opaque(files["decisions.eqg"])
    trace = row["answer"]
    assert tape.fingerprint == trace["raw"] and trace["shapes"] == len(tape)
    pen = surface.Surface()
    n = 0
    for (stop, size, ties), code in zip(
        trace["boundaries"], trace["feedback"], strict=True
    ):
        assert not pen.closed and size >= 0 and ties >= 1
        stroke = surface.Stroke(Folio(tape.cells[n : n + size]), stop, ties)
        n += size
        assert pen.book.receive(stroke) == code
        pen.path.append(stroke)
        pen.ids.append(code)
        pen.closed = code in pen.index.stops
    assert (
        1 <= len(pen.path) <= 48
        and (pen.closed or len(pen.path) == 48)
        and n == len(tape)
    )
    actual = pen.finish()
    assert actual.stop == trace["stop"] == row["stopped"]
    assert (
        actual.text == trace["text"] == row["text"]
        and actual.complete == trace["valid"] == row["complete"]
    )
    assert (
        actual.displayed.payload == files["answer.eqg"]
        and len(actual.displayed.ink) == row["positions"]
    )
    assert actual.displayed.ink.fingerprint == trace["visible"]
    png, boxes = reading_edition.printed(actual.displayed)
    assert png == files["answer.png"] and c.orjson.loads(c.orjson.dumps(boxes)) == c.orjson.loads(
        c.orjson.dumps(row["boxes"])
    )
    return len(actual.feedback)


def main(pin):
    t = s.begin("sealed")
    out = s.read("writing", pin)
    inp = s.read("data", out["data"])
    trained = s.read("terminal", out["terminal"])
    assert (
        trained["completed"] and trained["repeated"] and trained["data"] == out["data"]
    )
    bound = s.bind(
        s.R / "seal.py", s.path("writing"), s.path("terminal"), s.path("data")
    )
    data = list(c.consume(s.PANEL, inp["files"]["panel"]))
    totals = Counter()
    counts = Counter()
    stops = Counter()
    for i, (r, case) in enumerate(
        zip(c.consume(s.REPLIES, out["trace"]), s.askall(data), strict=True)
    ):
        (index, id_, arm), text, key = case
        assert (r["ordinal"], r["id"], r["arm"], r["png"]) == (index, id_, arm, key)
        assert r["visual"] == "vision"
        f = s.OUTPUT / str(i)
        files = {k: c.check(f / k, pin).read_bytes() for k, pin in r["files"].items()}
        images = []
        for k in ["question", "page"]:
            tag = "source/" + k + "/"
            item = language.Source(
                {x[len(tag) :]: files[x] for x in r["files"] if x.startswith(tag)}
            )
            if k == "question":
                assert item == language.see(text)
            else:
                with Image.open(s.photo(key)) as original:
                    assert (
                        original.size == item.image.size
                        and original.convert("RGB").tobytes() == item.image.tobytes()
                    )
            images.append(item.image.size)
        q, a = images
        assert r["grids"] == [
            list(reading_field.grid(a, 896)),
            list(reading_field.grid(q, 384)),
        ]
        totals[arm] += replay(r, files)
        counts[arm] += 1
        stops[r["stopped"]] += 1
    assert (
        counts == dict.fromkeys(s.ARMS, len(data) * 2)
        and sum(counts.values()) == out["count"]
    )
    s.publish(
        "sealed",
        t,
        bound,
        writing=pin,
        data=out["data"],
        terminal=out["terminal"],
        counts=counts,
        decisions=totals,
        stops=stops,
        trace=out["trace"],
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
