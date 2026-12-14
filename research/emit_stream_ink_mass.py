"""Score partitions, never read target boxes. Reuse exact prior calls by decision."""

from __future__ import annotations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
from radial import stream_ink_mass as m
from radial.stream_one_sign import original
from radial.stream_ink_crossings import decide
from research import reserve_stream_ink_mass as src, emit_stream_pitch as old
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import write, sha, read
from research.emit_stream_inline import cpu, receipt

OUT = src.PUBLIC / "freeze.json"
DIR = src.PRIVATE / "replies"
CODE = (
    "research/emit_stream_ink_mass.py",
    "radial/stream_ink_mass.py",
    "tests/test_stream_ink_mass.py",
    *old.CODE,
)


def restore(pin):
    src.verify(pin)
    past = old.check(src.OUTPUTS)
    confirmed, base, reader, _ = old.restore(src.BEFORE)
    assert past["bindings"] == confirmed and tuple(m.METHODS) == ("pitch", "square", "ink", "mass")
    return (
        dict(earlier=src.OUTPUTS, inputs=pin, fit=confirmed["fit"], files={k: sha(k) for k in CODE}),
        base,
        reader,
        past,
    )


def previous(label, past):
    file = label + ".jsonl.gz"
    return load_rows(old.DIR / file, past["files"][file])


def examine(base, engines, im, prior):
    choice = decide(base.sensor, base.limit, im)
    desk = engines["mass"].reader
    p = None if choice.kept else desk.propose(im)
    if p and p.count:
        props = m.properties(im, p, base.limit, all_modes=True)
        votes = {k: m.allowed(p, im.size, props, base.limit, desk.threshold, k) for k in m.METHODS}
        boxes = [list(b) for b in p.boxes(im.size)]
    else:
        props = boxes = []
        votes = dict.fromkeys(m.METHODS, False)
    row = dict(
        whole=choice.kept,
        proposal=p.count if p else 0,
        axis=p.axis if p else None,
        confidence=p.confidence if p else None,
        checks=votes,
        regions=props,
        boxes=boxes,
        size=im.size,
    )
    if prior is not None:
        assert prior["checks"]["pitch"] == votes["pitch"]
        assert all(row[k] == prior[k] for k in ("whole", "proposal", "axis", "confidence"))
        assert [list(v[:2]) for v in props] == prior["levels"]
        if "run" in prior and prior["run"]:
            assert prior["run"]["boxes"] == boxes and prior["run"]["axis"] == p.axis
    return row


def rows(tag, pin, base, engines, past, archive):
    added = tag == "extension"
    old_rows = None if added else previous(tag, past)
    for i, (record, raw) in enumerate(src.inputs(tag, pin)):
        im = original(raw)
        assert record["id"] == i and record["source"] == src.src.digest(raw)
        before = None if added else next(old_rows)
        if before is not None:
            assert before["id"] == i and before["source"] == record["source"]
        start = perf_counter()
        info = examine(base, engines, im, before)
        stage = perf_counter() - start
        keep = info["checks"]
        archive_from = None
        executed = None
        if added:
            models = (base, engines["mass"])
            if i % 2:
                models = models[::-1]
            pair = tuple(old.common.observation(c, raw, archive, im) for c in models)
            incumbent, actual = pair[::-1] if i % 2 else pair
            assert (actual["mode"] == "run") == keep["mass"]
            if not keep["mass"]:
                assert old.identity(incumbent) == old.identity(actual)
            executed = actual
            run = actual if keep["mass"] else None
        else:
            incumbent = before["old"]
            if before["run"] and any(keep.values()):
                run = before["run"]
                archive_from = "prior"
            else:
                run = None
        if run is None and any(keep.values()):
            which = next(k for k in reversed(m.METHODS) if keep[k])
            run = old.common.observation(engines[which], raw, archive, im)
            if which == "mass":
                executed = run
        if run is not None:
            if archive_from is None:
                archive_from = "current"
            assert run["mode"] == "run" and run["boxes"] == info["boxes"]
            assert run["axis"] == info["axis"] and run["length"] == info["proposal"]
        assert (incumbent["mode"] == "whole") == info["whole"]
        if i % 512 == 0:
            print(tag, i, flush=True)
        yield dict(
            id=i,
            source=record["source"],
            old=incumbent,
            run=run,
            archive=archive_from,
            observed=executed,
            decision_seconds=stage,
            **info,
        )
    if not added:
        assert next(old_rows, None) is None


def stability(base, engines, past):
    for j, ((origin, i, raw), before) in enumerate(
        zip(src.base.old.controls(), previous("stability", past), strict=True)
    ):
        assert [origin, i, src.src.digest(raw), j] == [
            before[k] for k in ("origin", "index", "source", "id")
        ]
        row = examine(base, engines, original(raw), before)
        yield dict(id=j, source=before["source"], origin=origin, index=i, **row)


def main(pin):
    start = perf_counter()
    cg = cpu()
    if DIR.exists() or OUT.exists():
        raise FileExistsError("Existing emission")
    bind, base, reader, past = restore(pin)
    engines = {k: m.mount(base, reader, k) for k in m.METHODS}
    with TemporaryDirectory(dir=src.PRIVATE) as tmp:
        d = Path(tmp) / "replies"
        d.mkdir()
        with ZipFile(d / "frames.zip", "x") as z:
            for tag in src.SETS:
                save_rows(d / (tag + ".jsonl.gz"), rows(tag, pin, base, engines, past, z))
        save_rows(d / "stability.jsonl.gz", stability(base, engines, past))
        assert bind == restore(pin)[0]
        files = {p.name: sha(p) for p in sorted(d.iterdir())}
        cost = receipt(cg, start)
        assert cost["seconds"] <= 5400 and not cost["swap_bytes"]
        d.rename(DIR)
        write(OUT, dict(bindings=bind, files=files, cost=cost))
    print(sha(OUT), cost)


def check(pin):
    if not pin or sha(OUT) != pin or not __debug__:
        raise ValueError("Require external emission pin")
    meta = read(OUT)
    if (
        restore(meta["bindings"]["inputs"])[0] != meta["bindings"]
        or {p.name: sha(p) for p in DIR.iterdir()} != meta["files"]
    ):
        raise ValueError("Emission changed")
    return meta


if __name__ == "__main__":
    main(*sys.argv[1:])
