"""Authenticate every actual display and retained feedback before opening answers."""

from zipfile import ZipFile
import sys
from collections import Counter
from research.visual_dialogue import common as c, responses
from research.twin_print.seal import readable
from research.ink_prediction import emit
from . import project, study as s, write

ROWS = s.W / "sealed.jsonl.gz"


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


def records(receipt, data):
    run = receipt["output"]
    assert run["stamp"] == write.stamp("plane", receipt["bindings"])
    with project.Cache(data) as cache:
        for item, (r, out) in zip(cache.turns, walk(cache, "plane", run), strict=True):
            n = len(r["record"]["feedback"])
            assert 1 <= n <= 128 and len(r["images"]) == 1 + (item["pos"] is not None)
            yield dict(
                {k: v for k, v in item.items() if k != "variants"},
                steps=n,
                images=r["images"],
                packet=r["packet"],
                marks=r["marks"],
                clear=readable(out.text, out),
                answer=out.text,
                stop=out.stop,
                size=r["record"]["size"],
                seconds=run["parts"][item["row"] // write.PART]["batch_s"][
                    item["row"] % write.PART
                ],
            )


def read(pin, replay=False):
    seal = s.read("sealed", pin)
    prod = s.read("write", seal["write"])
    meta = s.read("data", prod["data"])
    rows = list(c.consume(ROWS, seal["ledger"]))
    if replay:
        for r, x in zip(rows, records(prod, meta), strict=True):
            assert r == x
    assert len(rows) == project.N
    return rows, meta, seal


def main(pin):
    t = s.begin("sealed")
    prod = s.read("write", pin)
    data = s.read("data", prod["data"])
    rows = list(records(prod, data))
    counts = Counter(x["panel"] + "/" + x["view"] for x in rows)
    assert counts == {
        "reserved/full": 768,
        "reserved/last": 768,
        "reserved/predicted": 768,
        "pilot/predicted": 192,
    }
    assert len({(r["k"], r["view"]) for r in rows}) == project.N
    closes = Counter(x["stop"] for x in rows)
    b = prod["bindings"] | s.bind(
        s.path("write"), s.R / "seal.py", "research/twin_print/seal.py"
    )
    s.publish(
        "sealed",
        t,
        b,
        write=pin,
        data=prod["data"],
        ledger=c.rows(ROWS, rows),
        cases=len(rows),
        conditions=counts,
        stops=closes,
        steps=sum(x["steps"] for x in rows),
        inside=sum(x["seconds"] for x in rows),
        references_opened=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
