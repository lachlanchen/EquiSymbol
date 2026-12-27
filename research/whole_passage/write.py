"""Serial text-free page inference, preserving every visible stroke and stop."""

from contextlib import nullcontext

import sys
from zipfile import ZipFile
from research.visual_dialogue import responses
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from equisymbol.visual_dialogue import surface, reading_gain as gain
from research.visual_dialogue import common as c
from research.ink_prediction import emit, study as old
from . import engine
from research.parallel_pages.write import stamp
from . import project, study as s

PART = s.CHUNK


def directory(name, i):
    if name not in s.ARMS or i < 0 or i % PART or i >= 4 * 375 + 512:
        raise ValueError("Invalid output group")
    return s.W / "outputs" / name / f"{i:04d}"


class Addressed:
    """Add the call ordinal expected by the shared archive.

    The source's index identifies a passage and repeats across its questions,
    layouts and erasures. Preserve it and the input file unchanged.
    """

    def __init__(self, cache):
        self.turns = []
        self.prompt = cache.prompt
        for i, (item, (call,)) in enumerate(zip(cache.turns, cache.seq, strict=True)):
            assert call.i == i and item.get("row", i) == i
            stored = dict(item, row=i)
            info = emit.address(stored, call, i)
            assert info["images"] == [item["shown"]]
            self.turns.append(stored)


def run(net, cache, name, tag, delta=None):
    parts = []
    reused = []
    tick = perf_counter()
    with cache as source:
        addressed = Addressed(source)
        for i in range(0, len(source.seq), PART):
            batch = source.seq[i : i + PART]
            dst = directory(name, i)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                meta = c.read(dst / "part.json")
                for path, h in meta["files"].items():
                    c.check(dst / path, h)
                reused.append(i)
            else:
                with TemporaryDirectory(dir=dst.parent) as tmp:
                    folder = Path(tmp) / "stream"
                    folder.mkdir()
                    meta = emit.write(folder, net, delta, addressed, batch, i, tag)
                    emit.validate(meta, batch, i, tag)
                    c.save(folder / "part.json", meta)
                    folder.rename(dst)
            emit.validate(meta, batch, i, tag)
            parts.append(meta)
            if (i + len(batch)) % 128 == 0:
                print(name, i + len(batch), round(perf_counter() - tick, 3), flush=True)
    return dict(parts=parts, reused=reused, stamp=tag, elapsed=perf_counter() - tick)


def walk(cache, arm, report):
    addressed = Addressed(cache)
    for start, part in zip(
        range(0, len(cache.seq), PART), report["parts"], strict=True
    ):
        batch = cache.seq[start : start + PART]
        emit.validate(part, batch, start, report["stamp"])
        folder = directory(arm, start)
        if c.read(folder / "part.json") != part:
            raise ValueError("Changed part")
        rows = c.consume(folder / emit.ITEMS, part["files"][emit.ITEMS])
        seen = set()
        with ZipFile(
            c.check(folder / emit.PACKETS, part["files"][emit.PACKETS])
        ) as archive:
            for i, ((call,), row) in enumerate(zip(batch, rows, strict=True), start):
                assert i == call.i
                addr = emit.address(addressed.turns[i], call, i)
                assert all(row[k] == v for k, v in addr.items())
                output = responses.replay(archive, row, seen)
                assert row["record"]["valid"] == output.complete
                if output.text is not None:
                    assert output.text == "".join(output.displayed.characters)
                yield row, output
            assert len(seen) == part["assets"] == len(archive.namelist())
            assert set(archive.namelist()) == {x + ".eqg" for x in seen}


def main(pin, arm):
    name = "write-" + arm
    tick = s.begin(name, True)
    assert arm in s.ARMS
    fit = s.read("fit", pin)
    assert fit["first_verified"] and fit["distinct"] == 2
    data = s.read("data", fit["data"])
    assert (fit["totals"]["questions"], fit["totals"]["labels"]) == (
        data["training"],
        data["actions"],
    )
    bind = fit["bindings"] | s.bind(
        s.path("fit"),
        s.R / "write.py",
        old.R / "emit.py",
        c.M / "ink_writer.py",
        *(engine.file(k) for k in s.FITS),
    )
    for k in s.FITS:
        c.check(engine.file(k), fit["updates"][k]["sha"])
    gpu = {}
    weight = None
    with engine.loaded(gpu, fit["cert"]) as net:
        surface.partner()
        assert (
            gpu["plane"] == fit["gpu"]["plane"]
            and gpu["origin"] == fit["gpu"]["origin"]
        )
        change = nullcontext()
        if arm in s.FITS:
            provenance = fit["updates"][arm]
            weight = provenance["sha"]
            state = gain.read(engine.file(arm), digest=weight)
            assert gain.identity(state) == provenance["terminal"]
            change = gain.install(net.model, state, origin=gpu["origin"])
        with change:
            output = run(net, project.Lessons(data, False), arm, stamp(arm, bind))
    count = sum(k["cases"] for k in output["parts"])
    assert count == data["requests"]
    seconds = sum(sum(k["batch_s"]) for k in output["parts"])
    s.publish(
        name,
        tick,
        bind,
        arm=arm,
        weight=weight,
        fit=pin,
        data=fit["data"],
        cert=fit["cert"],
        output=output,
        model_s=seconds,
        gpu=gpu,
        cases=count,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
