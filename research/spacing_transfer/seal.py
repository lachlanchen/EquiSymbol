"""Replay the ink and bind both views before scoring any condition."""

from itertools import product
import sys
from zipfile import ZipFile

from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from research.twin_print import seal as prior, draw
from . import project, write, study as s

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


def records(rec, data, repeat):
    twin = s.base.read("sealed", data["twin"])
    assert rec["replies"] == 5 * s.N and set(rec["output"]) == set(s.PLANS)
    for r in prior.validate(twin, restore_again=repeat):
        if r["panel"] == "reserved":
            yield dict(r, version="raw")

    for name in s.PLANS:
        arm, version = name.split("-")
        report = rec["output"][name]
        assert report["stamp"] == write.stamp(name, rec["bindings"])
        with project.inputs(data, name) as cache:
            for turn, (r, out) in zip(
                cache.turns, walk(cache, name, report), strict=True
            ):
                row = turn["row"]
                assert r["images"] == [turn["source"]] and r["id"] == turn["id"]
                assert turn["layout"] == draw.LAYOUTS[row % 2]
                n = len(r["record"]["feedback"])
                assert 1 <= n <= 128
                yield dict(
                    arm=arm,
                    panel="reserved",
                    version=version,
                    row=row,
                    case=turn["id"],
                    layout=turn["layout"],
                    article=turn["ordinal"],
                    question=turn["i"],
                    source=turn["source"],
                    images=r["images"],
                    packet=r["packet"],
                    raw=r["marks"],
                    steps=n,
                    visible=r["record"]["visible"],
                    size=r["record"]["size"],
                    stop=out.stop,
                    clear=prior.readable(out.text, out),
                    answer=out.text,
                    seconds=report["parts"][row // write.PART]["batch_s"][
                        row % write.PART
                    ],
                )
        print("verified", name, flush=True)


def check(rows):
    assert len(rows) == 8 * s.N
    assert {(r["arm"], r["row"], r["version"]) for r in rows} == set(
        product(s.ARMS, range(s.N), ("raw", "flow"))
    )
    assert len({(r["row"], r["version"], r["source"]) for r in rows}) == 2 * s.N
    assert all(
        r["row"]
        == r["article"] * 4 + r["question"] * 2 + draw.LAYOUTS.index(r["layout"])
        for r in rows
    )


def restore(pin, repeat=False):
    closed = s.read("sealed", pin)
    assert not closed["targets_opened"]
    rows = list(c.consume(ROWS, closed["ledger"]))
    check(rows)
    if repeat:
        rec = s.read("write", closed["write"])
        data = s.read("data", rec["data"])
        assert rows == list(records(rec, data, False))
    return closed, rows


def main(pin):
    t = s.begin("sealed")
    rec = s.read("write", pin)
    data = s.read("data", rec["data"])
    rows = list(records(rec, data, True))
    check(rows)
    b = rec["bindings"] | s.bind(s.path("write"), s.R / "seal.py")
    s.publish(
        "sealed",
        t,
        b,
        write=pin,
        preparation=rec["data"],
        targets_opened=False,
        twin=data["twin"],
        ledger=c.rows(ROWS, rows),
        responses=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
