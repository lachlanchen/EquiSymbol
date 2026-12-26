"""Process the actual preselected plates again including their batch context."""

from io import BytesIO
from zipfile import ZipFile
import sys

from research.visual_dialogue import common as c, prepare, responses
from research.reading_field import study as device
from research.ink_prediction import study as old, learner, emit
from equisymbol.visual_dialogue import surface, ink_writer, ink
from research.page_rhythm import select
from . import study as s, seal, project


def first(table, cache, model, proc):
    keys = {}
    bank = prepare.Store(proc, BytesIO())
    n = 0
    for i, r in enumerate(c.consume(s.PLANS, table["plans"])):
        if r["ordinal"] != 0:
            continue
        assert r["subject"] == s.SUBJECTS[n]
        n += 1
        for rev in (0, 1):
            row = cache.turns[i * 2 + rev]
            assert row["source"] == r["id"] and row["reverse"] == rev
            for mode in s.FACES:
                raw = select.image(select.content(r, rev), mode)
                page, _, decision = model.read(raw)
                v = row["views"][mode]
                assert v["decision"] == decision
                route = v["paths"]["automatic"]
                plane = project.variant(page, bank)
                planned = row["variants"][route]
                restored = cache.prompt(planned)
                assert tuple(plane["ids"]) == restored.ids
                assert planned["planes"][0]["rgb"] == ink.visual_hash(page)
                f = plane["planes"][0]
                region = bank.fp.getbuffer()[
                    f["offset"] : f["offset"] + f["size"]
                ].tobytes()
                import zlib

                assert (
                    zlib.decompress(region)
                    == prepare.pack(restored.planes[0].values).numpy().tobytes()
                )
                keys[row["row"], route] = c.digest(c.orjson.dumps(decision))
    assert n == len(s.SUBJECTS) and len(keys) == n * 6
    return keys


def check(net, cache, records, keys):
    done = []
    repeat = 0
    for num, batch in enumerate(cache.seq):
        if not any((q.i, q.key) in keys for q in batch):
            continue
        calls = [cache.prompt(cache.turns[q.i]["variants"][q.key]) for q in batch]
        out = ink_writer.write(net, calls, None, limit=s.CAP)
        repeat += 1
        with ZipFile(BytesIO(), "w") as fd:
            seen = set()
            for q, ans in zip(batch, out, strict=True):
                key = (q.i, q.key)
                if key not in keys:
                    continue
                reply = emit.address(cache.turns[q.i], q, num) | responses.archive(
                    fd, seen, ans
                )
                if c.orjson.loads(c.orjson.dumps(reply)) != records[key]:
                    raise ValueError("Live visual answer mismatch")
                done.append([*key, keys[key], reply["packet"]])
    assert len(done) == len(keys)
    return dict(
        checked=c.digest(c.orjson.dumps(done)), matched=len(keys), groups=repeat
    )


def main(pin):
    t = s.begin("replay", True)
    item, data = seal.read(pin)
    table = s.read("selection", data["selection"])
    model = project.model(table)
    scope = item["bindings"] | s.bind(
        s.path("write"), s.R / "seal.py", s.R / "replay.py"
    )
    gpu = {}
    with project.Cache(data) as cache, device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        keys = first(table, cache, model, proc)
        records = {
            (r["row"], r["view"]): r
            for r in seal.walk(cache, item["report"], pixels=False)
        }
        assert len(records) == data["cases"]
        result = check(net, cache, records, keys)
    s.publish("replay", t, scope, gpu=gpu, write=pin, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
