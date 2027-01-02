"""Check actual image streams and the replies to controlled changes in their ink."""

from pathlib import Path
import json
import os
import sys
from tempfile import TemporaryDirectory

from equisymbol.paired_stream import PairedStrip
from research.field_batches import launch, shipping
from research.visual_dialogue import common as c
from tools import field_bundle

E = c.BASE / "reusing-ink"
IN = c.BASE / "notice-glyphs.jsonl"
PLAN = "3982bfd545485fcae7c260a072fd1ed737765f0c15c65fd2da7ee398e5ebad33"
MANIFEST = "3246182007ba94243749680d0ec6ccfd1a124e64627543229eba5f89df34ff39"
ORIGINAL = "39478a23dd5b86f6414026a6bc38eeb057b8ffdabc9749a7b6107fc17aa50315"


def check_parts(specs, earlier, combined):
    # Independent of the runtime join and the binary compression of each layer.
    facts = []
    at = 0
    for chunk in specs:
        lo, hi = chunk["take"]
        prev = earlier[chunk["reply"]]
        assert 0 <= lo < hi <= len(prev)
        for n in ("original", "reading"):
            a = getattr(prev, n).cells
            b = getattr(combined, n).cells
            for t in range(hi - lo):
                old, new = a[lo + t], b[at + t]
                assert old.width == new.width and old.height == new.height
                assert old.rgba == new.rgba
        facts.append(
            dict(source=chunk["reply"], take=[lo, hi], target=[at, at + hi - lo])
        )
        at += hi - lo
    assert len(combined) == at
    return facts


def inspect(folder, jobs, rows):
    ledger = {}
    earlier = {}
    assets = {}
    assert len(jobs) == len(rows) == 12
    for j, (row, job) in enumerate(zip(rows, jobs, strict=True), 1):
        assert row["line"] == j
        if row.get("error"):
            ledger[j] = dict(complete=False, line=j, error=row["error"])
            continue
        at = folder / f"{j:04d}"
        assert row["mode"] == job["mode"] and row["folder"] == at.name
        trace = c.read(at / "trace.json")
        assert trace["status"] == row["status"] and trace["path"] == row["path"]
        states = {}
        record = dict(addresses=states, **row, bounds=trace.get("bounds"))
        ledger[j] = record
        for role in ("input", "question", "answer", "citation"):
            base = at / role
            if not base.exists():
                continue
            states[role] = launch.check_record(base)
            packet = (base / "reading.eqr").read_bytes()
            pair = PairedStrip.loads(packet)
            spec = job.get({"input": "page", "question": "question"}.get(role))
            if isinstance(spec, dict):
                if "reply" in spec:
                    source = spec["reply"]
                    assert (
                        pair == earlier[source]
                        and states[role] == ledger[source]["sha256"]
                    )
                if "parts" in spec:
                    record["ranges"] = check_parts(spec["parts"], earlier, pair)
                if "file" in spec and spec["file"].endswith(".eqr"):
                    assert pair == PairedStrip.loads(
                        (c.BASE / spec["file"]).read_bytes()
                    )
            if row.get("stream") == f"{j:04d}/{role}/reading.eqr":
                assert states[role] == row["sha256"]
                assert c.read(base / "record.json")["text"] == row["text"]
                if row["complete"]:
                    earlier[j] = pair
                for name in ("reading.eqr", "reading.png", "original.png"):
                    assets[f"{j:02d}-" + name] = (base / name).read_bytes()
        if row["complete"]:
            assert j in earlier
    changes = {}
    for n in (4, 6):
        if 1 in earlier and n in earlier:
            a, b = earlier[1], earlier[n]
            assert len(a) == len(b)
            changes[n] = {
                key: [
                    k
                    for k, (x, y) in enumerate(
                        zip(getattr(a, key).cells, getattr(b, key).cells, strict=True)
                    )
                    if x.digest != y.digest
                ]
                for key in ("original", "reading")
            }
    sign = (
        all(k in earlier for k in (10, 11, 12))
        and earlier[10] == earlier[12]
        and len(earlier[10]) == 1
    )
    # Only now compare the reading with the displayed strings.
    results = []
    for index, target in [
        (3, "30 July"),
        (5, "31 July"),
        (7, "18 July"),
        (8, "30 July"),
        (9, "30 July"),
    ]:
        entry = ledger[index]
        ok = (
            entry["complete"] and entry["text"] == target and entry.get("stop") == "eos"
        )
        results.append(dict(line=index, target=target, exact=ok))
    expected = (
        all(k in earlier for k in (1, 2, 4, 6))
        and len(earlier[1]) == 76
        and ledger[4]["text"] == ledger[1]["text"].replace("30 July", "31 July")
        and ledger[6]["text"] == ledger[1]["text"].replace("30 July", "18 July")
    )
    return dict(
        jobs=list(ledger.values()),
        changes={str(k): v for k, v in changes.items()},
        dates=results,
        followed=sum(r["exact"] for r in results),
        original=expected,
        sign=sign,
        reopened=len(earlier),
    ), assets


def main(pin):
    os.umask(0o077)
    clock = c.start()
    destination = E / "check.json"
    assert not destination.exists()
    release = c.read(shipping.E / "check.json", pin)
    assert release["verified"]
    root = (shipping.W / "edition").resolve(strict=True)
    package = field_bundle.port.verify(
        root, expected=release["package"]["sha256"], external=False
    )
    exe = c.check(root / "tools/ilm-field-studio", release["command"])
    photo = c.read(launch.BASE / "verify.json", launch.OLD)
    glyph = c.read(c.BASE / "glyph-studio/trial.json", ORIGINAL)
    marker = "en-0-answer-0.eqr"
    src = [
        c.check(launch.BASE / "examples" / name, photo["assets"][name])
        for name in ("notice0-page.png", "notice0-ask.png")
    ]
    marker_path = c.check(
        c.BASE / "glyph-studio/trial" / marker, glyph["assets"][marker]
    )
    b = c.pins(
        [
            c.check(E / "protocol.md", PLAN),
            c.check(IN, MANIFEST),
            shipping.E / "check.json",
            launch.BASE / "verify.json",
            c.BASE / "glyph-studio/trial.json",
            *src,
            marker_path,
            "research/field_batches/intervention.py",
            "research/field_batches/launch.py",
            "research/field_batches/shipping.py",
            "equisymbol/field_studio/batch.py",
            "equisymbol/paired_stream.py",
            "tests/test_field_parts.py",
        ]
    )
    jobs = [json.loads(v) for v in IN.read_bytes().splitlines()]
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        assert not base.is_relative_to(Path.cwd())
        meta, rows = launch.execute(
            exe, base, ["--batch", IN.resolve(), "--out", "results"], None, [0, 2, 3]
        )
        result, assets = inspect(base / "results", jobs, rows)
        size = sum(f.stat().st_size for f in base.rglob("*") if f.is_file())
        assert size < 128 << 20
    out = E / "answers"
    out.mkdir(exist_ok=True)
    printed = {}
    for name, raw in assets.items():
        printed[name] = c.install(out / name, lambda f: f.write(raw))
        c.check(out / name, c.digest(raw))
    print("checks", result["reopened"], result["sign"], result["followed"], flush=True)
    c.verify(b)
    assert package == field_bundle.port.verify(root, external=False)
    cost = c.cost(clock)
    assert cost["wall_s"] < 1200 and cost["memory.swap.peak"] == "0"
    record = dict(
        stage="check",
        verified=True,
        bindings=b,
        release=pin,
        controller=cost,
        process=meta,
        resources=size,
        assets=printed,
        **result,
    )
    print(destination, c.save(destination, record), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
