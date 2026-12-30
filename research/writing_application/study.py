"""Public examples, independent of the private story comparison."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from equisymbol import answer_trace as a
from equisymbol.visual_dialogue.print_run import recover
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.passage_application import examples
from research.visual_dialogue import common as c

R = Path("research/writing_application")
A = c.BASE / "writing-application"
W = c.HOME / A.name
STUDY = A.parent / "continuing-ink"
ITEMS = A.parent / "passage-application/questions.json"
PLAN = "bd6d739a3be8c295a83712a46a9d4a2d9df967022e17bb62ac5fa30b2d257aad"
METHODS = ("typed", "ids", "glyphs", "picture", "reentry")
CODE = [
    "equisymbol/" + n + ".py"
    for n in (
        "answer_trace",
        "story_writer",
        "continuing_ink",
        "stream_camera",
        "page_packets",
        "turn_reader",
        "visible_reply",
        "visual_dialogue/print_run",
    )
]


def roster():
    rows = c.read(ITEMS, examples.ITEMS)
    assert len(rows) == 6 and len(set(x["key"] for x in rows)) == 6
    for row in rows:
        assert len(row["queries"]) == 2
        body = examples.paragraph(row)
        for q, expected in row["queries"]:
            yield row["key"], body, q, expected


def closed(name, pin):
    r = c.read(A / (name + ".json"), pin)
    c.verify(r["bindings"])
    for member, digest in r["files"].items():
        c.check(A / member, digest)
    return r


def packet(base, meta, read):
    naked = read(base + ".eqg")
    png = read(base + ".png")
    assert c.digest(png) == meta["png"] and c.digest(naked) == meta["packet"]
    x = Carrier.receive(lexicon(), naked)
    with Image.open(BytesIO(png)) as photo:
        cuts = recover(photo, meta["boxes"])
    assert not x.corrections and cuts == x.ink and meta["marks"] == len(cuts)
    assert len(x.unidentified) == meta["unidentified"]
    assert meta["text"] == (None if x.unidentified else "".join(x.characters))
    assert meta["addresses"] == (None if x.unidentified else list(x.addresses))
    return cuts


def audit(record, read):
    """All attributions must hold twice, in observed ink and in the model space."""
    assert record["schema"] == 1 and record["assets"] == a.PINS
    checks = {}
    photos = record["documents"]
    cases = {
        name: (
            packet(name, row["input"], read),
            packet(name + "-proposed", row["proposed"], read),
        )
        for name, row in photos.items()
    }
    assert set(cases) == {"page", "question"} and set(record["answers"]) == set(a.NAMES)
    assert all(len(x) == len(y) > 0 for x, y in cases.values())
    for key, sample in record["answers"].items():
        trail = sample["trace"]
        span = sample["stop"] == "complete"
        assert span == (key == "root")
        if not span:
            assert sample["stop"] in ("eos", "cap")
            assert (sample["terminal"][0] == 0) == (sample["stop"] == "eos")
        hits = dict(page=0, question=0, drawn=0)
        if not trail:
            assert (
                not span and sample["proposed"] is None and sample["evidence"] is None
            )
        else:
            visual = packet(key, sample["proposed"], read)
            raw = packet(key + "-evidence", sample["evidence"], read)
            assert len(visual) == len(raw) == len(trail)
            for j, u in enumerate(trail):
                f = u["field"]
                pos = u["site"]
                route = u["route"]
                if f is None:
                    assert pos is None and route == ("bank" if span else "drawing")
                    assert raw.cells[j] == visual.cells[j]
                    hits["drawn"] += 1
                else:
                    src, dst = cases[f]
                    assert (
                        isinstance(pos, int)
                        and not isinstance(pos, bool)
                        and 0 <= pos < len(src)
                    )
                    assert (
                        raw.cells[j] == src.cells[pos]
                        and visual.cells[j] == dst.cells[pos]
                    )
                    hits[f] += 1
                    if span:
                        assert (
                            f == "page"
                            and route == "range"
                            and pos == trail[0]["site"] + j
                        )
                    else:
                        assert route in ("step", "point")
                        if route == "step":
                            assert key == "continue" and pos and j
                if not span:
                    assert (
                        0 < u["part"] <= u["probability"] + 1e-5
                        and abs(u["total"] - 1) < 1e-4
                    )
        checks[key] = hits
    return checks


def paths(record):
    """A canonical projection comparable even with different raw source fonts."""
    return {
        name: [
            None if v["proposed"] is None else v["proposed"]["packet"],
            v["stop"],
            [(p["route"], p["field"], p["site"]) for p in v["trace"]],
        ]
        for name, v in record["answers"].items()
    }


def samples(pin):
    data = closed("run", pin)
    with ZipFile(A / "replies.zip") as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        for row in c.consume(A / "calls.jsonl.gz", data["files"]["calls.jsonl.gz"]):
            payloads = {
                name: z.read(digest) for name, digest in row["payloads"].items()
            }
            assert all(
                c.digest(blob) == row["payloads"][name]
                for name, blob in payloads.items()
            )
            yield row, payloads
