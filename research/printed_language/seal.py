"""Restore each visual answer, freeze readings, shuffle the long-page review."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
from PIL import Image
from radial.stream_folio import png
from equisymbol.visual_dialogue import exchange, ink
from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from . import project, study as s, write

REVIEW = s.W / "review"
LEDGER = "readings.jsonl.gz"


def verified(pins):
    assert set(pins) == set(s.ARMS)
    arms = {k: s.read("write-" + k, pins[k]) for k in s.ARMS}
    for k, v in arms.items():
        assert v["arm"] == k and v["stamp"] == write.stamp(k, v["bindings"])
    for field in ("data", "rotations", "values"):
        assert len({r[field] for r in arms.values()}) == 1
    return arms, s.read("data", arms["original"]["data"])


def readable(text, output):
    value = output.displayed
    return bool(
        text
        and text.strip()
        and "\ufffd" not in text
        and not value.unidentified
        and not value.corrections
        and text == "".join(value.characters)
        and len(text) == len(value.ink)
    )


def walk(cache, arm, report):
    for start, part in zip(
        range(0, len(cache.seq), write.PART), report["parts"], strict=True
    ):
        batch = cache.seq[start : start + write.PART]
        emit.validate(part, batch, start, report["stamp"])
        folder = write.directory(arm, start)
        if c.read(folder / "part.json") != part:
            raise ValueError("Changed part")
        rows = c.consume(folder / emit.ITEMS, part["files"][emit.ITEMS])
        seen = set()
        with ZipFile(
            c.check(folder / emit.PACKETS, part["files"][emit.PACKETS])
        ) as archive:
            for i, ((call,), row) in enumerate(zip(batch, rows, strict=True), start):
                assert i == call.i
                addr = emit.address(cache.turns[i], call, i)
                assert all(row[k] == v for k, v in addr.items())
                output = responses.replay(archive, row, seen)
                assert row["record"]["valid"] == output.complete
                if output.text is not None:
                    assert output.text == "".join(output.displayed.characters)
                yield row, output
            assert len(seen) == part["assets"] == len(archive.namelist())
            assert set(archive.namelist()) == {x + ".eqg" for x in seen}


def board(prefix, answer):
    visible = Image.open(BytesIO(exchange.preview(answer))).convert("RGB")
    w = max(prefix.width, visible.width)
    a = Image.new("RGB", (w, prefix.height + visible.height + 23), "white")
    a.paste(prefix, (0, 0))
    a.paste("#4a596a", (0, prefix.height + 10, w, prefix.height + 13))
    a.paste(visible, (0, prefix.height + 23))
    return png(a)


def sortkey(source, visible):
    return c.digest("1200481/" + source + "/" + visible)


def compare(cache, inputs, arms, folder=None):
    unique = {}
    readings = []
    for arm, v in arms.items():
        for orig, turn, (row, out) in zip(
            inputs, cache.turns, walk(cache, arm, v), strict=True
        ):
            assert orig["id"] == turn["id"] == row["id"]
            assert orig["sha256"] == turn["source"]
            assert row["images"] == [ink.visual_hash(project.image(orig))]
            r = row["record"]
            key = None
            if turn["task"] == "book" and turn["view"] == "normal":
                key = sortkey(orig["sha256"], r["visible"])
                b = board(project.image(orig), out.displayed.ink)
                if key not in unique:
                    unique[key] = c.digest(b)
                    if folder is not None:
                        (folder / (key + ".png")).write_bytes(b)
                else:
                    assert unique[key] == c.digest(b)
            readings.append(
                dict(
                    arm=arm,
                    case=turn["id"],
                    source=turn["source"],
                    row=turn["row"],
                    visible=r["visible"],
                    packet=row["packet"],
                    raw=row["marks"],
                    steps=len(r["feedback"]),
                    shapes=r["shapes"],
                    size=r["size"],
                    answer=out.text,
                    clear=readable(out.text, out),
                    stop=out.stop,
                    card=key,
                    seconds=v["parts"][turn["row"] // write.PART]["batch_s"][
                        turn["row"] % write.PART
                    ],
                )
            )
        print("verified", arm, flush=True)
    assert len(readings) == 864
    assert len(unique) >= 12 and len(unique) <= 48
    return readings, dict(sorted(unique.items()))


def validate(record, *, restore=False):
    for key, pin in record["cards"].items():
        c.check(REVIEW / (key + ".png"), pin)
    assert {p.stem for p in REVIEW.glob("*.png")} == set(record["cards"])
    rows = list(c.consume(REVIEW / LEDGER, record["private"]))
    arms, data = verified(record["arms"])
    if restore:
        with project.Cache(data) as cache:
            original, cards = compare(cache, project.source_records(), arms)
            assert original == rows and cards == record["cards"]
    return rows


def main(*pins):
    t = s.begin("sealed")
    hashes = dict(zip(s.ARMS, pins, strict=True))
    arms, data = verified(hashes)
    bound = s.bind(
        s.R / "seal.py", c.M / "exchange.py", *(s.path("write-" + k) for k in s.ARMS)
    )
    for a in arms.values():
        bound |= a["bindings"]
    if REVIEW.exists():
        raise FileExistsError(REVIEW)
    inputs = project.source_records()
    with TemporaryDirectory(dir=s.W) as tmp, project.Cache(data) as cache:
        folder = Path(tmp) / "review"
        folder.mkdir()
        observations, cards = compare(cache, inputs, arms, folder)
        digest = c.rows(folder / LEDGER, observations)
        c.verify(bound)
        folder.rename(REVIEW)
    s.publish(
        "sealed",
        t,
        bound,
        arms=hashes,
        data=arms["original"]["data"],
        cards=cards,
        private=digest,
        responses=len(observations),
        stops=Counter(r["stop"] for r in observations),
        groups=Counter(r["arm"] for r in observations),
        reference_text_read=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
