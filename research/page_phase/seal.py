"""Replay every view, every original colour and every decision before grading."""

import sys
from zipfile import ZipFile
from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from research.printed_language import seal as previous, study as old
from equisymbol.visual_dialogue import ink
from . import project, study as s, write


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


def read(pin):
    report = s.read("write", pin)
    data = s.read("data", report["data"])
    inputs = [
        row
        for row in project.prior.source_records()
        if row["original_case"].startswith("qa_")
    ]
    assert len(inputs) == 192
    with project.Cache(data) as cache:
        for i, (turn, (row, answer)) in enumerate(
            zip(cache.turns, walk(cache, "original", report), strict=True)
        ):
            orig = inputs[i % 192]
            view = s.VIEWS[i // 192]
            assert turn["id"] == view + "/" + orig["id"] == row["id"]
            assert turn["source"] == orig["sha256"]
            page = project.prior.image(orig)
            viewed, mapping = project.layer.project(page, view)
            assert c.digest(c.orjson.dumps(mapping)) == turn["map_sha"]
            assert mapping.recover(viewed).tobytes() == page.tobytes()
            assert row["images"] == [ink.visual_hash(viewed)]
            assert viewed.width * viewed.height == turn["projected"] * 1024
            rec = row["record"]
            yield dict(
                arm=view,
                case=orig["id"],
                row=i,
                source=orig["sha256"],
                packet=row["packet"],
                image=row["images"][0],
                steps=len(rec["feedback"]),
                size=rec["size"],
                answer=answer.text,
                clear=previous.readable(answer.text, answer),
                stop=answer.stop,
                card=None,
                marks=row["marks"],
                seconds=report["parts"][i // write.PART]["batch_s"][i % write.PART],
                positions=turn["projected"],
            )


def checksum(rows):
    return c.digest(c.orjson.dumps(rows, option=c.orjson.OPT_SORT_KEYS))


def main(pin):
    t = s.begin("sealed")
    report = s.read("write", pin)
    bound = report["bindings"] | s.bind(
        s.path("write"), s.R / "seal.py", old.R / "seal.py"
    )
    rows = list(read(pin))
    assert len({r["arm"] + r["case"] for r in rows}) == len(rows) == project.N
    s.publish(
        "sealed",
        t,
        bound,
        write=pin,
        data=report["data"],
        digest=checksum(rows),
        cases=len(rows),
        restored=len(rows),
        new_reference_access=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
