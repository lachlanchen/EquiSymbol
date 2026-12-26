"""Check all complete pages and emitted strokes before comparing either answer."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
from equisymbol.visual_dialogue import ink
from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from . import project, study as s, write

REVIEW = s.W / "observations"
LEDGER = "readings.jsonl.gz"


def verified(pins):
    assert set(pins) == set(s.ARMS)
    arms = {k: s.read("write-" + k, pins[k]) for k in s.ARMS}
    for k, v in arms.items():
        assert v["arm"] == k and v["stamp"] == write.stamp(k, v["bindings"])
    for field in ("data", "rotations", "values", "pilot"):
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


def recover(cache, data, arms):
    panel = s.read("panel", data["panel"])
    for arm, report in arms.items():
        sources = project.inputs(panel)
        for (src, pic), turn, (row, out) in zip(
            sources, cache.turns, walk(cache, arm, report), strict=True
        ):
            assert src["id"] == turn["id"] == row["id"]
            assert src["source"] == turn["source"]
            assert row["images"] == ([ink.visual_hash(pic)] if pic is not None else [])
            assert all(
                src[k] == turn[k] for k in ("row", "article", "question", "view")
            )
            rec = row["record"]
            i = turn["row"]
            yield dict(
                arm=arm,
                case=turn["id"],
                article=turn["article"],
                question=turn["question"],
                view=turn["view"],
                source=turn["source"],
                row=i,
                visible=rec["visible"],
                packet=row["packet"],
                raw=row["marks"],
                steps=len(rec["feedback"]),
                size=rec["size"],
                answer=out.text,
                clear=readable(out.text, out),
                stop=out.stop,
                seconds=report["parts"][i // write.PART]["batch_s"][i % write.PART],
            )
        print("checked", arm, flush=True)


def validate(record, restore=False):
    rows = list(c.consume(REVIEW / LEDGER, record["private"]))
    arms, data = verified({k: record["arms"][k] for k in s.ARMS})
    assert len(rows) == record["responses"] == len(arms) * data["turns"]
    if restore:
        with project.Cache(data) as cache:
            assert rows == list(recover(cache, data, arms))
    return rows


def main(*pins):
    t = s.begin("sealed")
    hashes = dict(zip(s.ARMS, pins, strict=True))
    arms, data = verified(hashes)
    b = s.bind(
        s.R / "seal.py", c.M / "exchange.py", *(s.path("write-" + k) for k in s.ARMS)
    )
    for a in arms.values():
        b |= a["bindings"]
    if REVIEW.exists():
        raise FileExistsError(REVIEW)
    with TemporaryDirectory(dir=s.W) as tmp, project.Cache(data) as cache:
        folder = Path(tmp) / "observations"
        folder.mkdir()
        observations = list(recover(cache, data, arms))
        assert len(observations) == 4 * data["turns"]
        digest = c.rows(folder / LEDGER, observations)
        c.verify(b)
        folder.rename(REVIEW)
    s.publish(
        "sealed",
        t,
        b,
        arms=hashes,
        data=arms["original"]["data"],
        pilot=arms["original"]["pilot"],
        panel=data["panel"],
        private=digest,
        responses=len(observations),
        stops=Counter(x["stop"] for x in observations),
        groups=Counter(x["arm"] for x in observations),
        labels_opened_by_inference=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
