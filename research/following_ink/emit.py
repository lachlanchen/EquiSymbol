"""Issue the full law, the counterfactual generator and the old model before joining gold."""

from collections import Counter
import sys
import time
from zipfile import ZipFile, ZIP_STORED
from statistics import mean
import torch

from equisymbol.following_ink import runs, write
from equisymbol.ink_translation.reading import Input
from research.ink_translation import read as past, emit as original
from . import study as s, preflight, initialize, bank, camera, fit, certificate
from .study import c

THEORY = "677ffad838d72b354f4a11e247e323105a2d943584c24e1c683fda600e392aa6"
TRACES = "routes.jsonl.gz"
ANSWERS = "decisions.jsonl.gz"
ADDRESS = "use.jsonl.gz"
PACKETS = "written.zip"
MODES = ("full", "generate", "write")
BATCH = 32
BINDINGS = (
    [s.R / (a + ".py") for a in ("camera", "certificate", "emit", "fit", "initialize")]
    + [s.E / (a + ".py") for a in ("runs", "model", "write")]
    + [
        s.initial.R / (a + ".py")
        for a in ("emit", "read", "parity", "initialize", "train")
    ]
    + [s.initial.E / (a + ".py") for a in ("model", "reading", "pen")]
)


def verify_inputs(doc, pipe):
    table = s.prior("inputs")
    cases = {}
    for owner, roster, files in (
        (table, past.PACKETS, past.STRIPS),
        (doc, camera.PAGES, camera.INK),
    ):
        old = owner is table
        rows = s.initial.rows if old else s.rows
        local = s.initial.file if old else s.file
        with ZipFile(local(owner, files)) as images:
            for row in rows(owner, roster):
                panel = row["panel"] if old else "document"
                key = row["order"] if old else row["id"]
                assert (panel, key) not in cases
                cases[panel, key] = row
                for view in past.VIEWS:
                    x = row[view]
                    if x["packet"] is None:
                        assert (
                            view == "picture"
                            and x["status"] == "unread"
                            and not x["marks"]
                        )
                    else:
                        blob = images.read(x["packet"] + ".eqr")
                        assert c.digest(blob) == x["packet"]
                        recovered = pipe.inspect(blob)
                        assert (
                            recovered.status == x["status"]
                            and recovered.runs == x["runs"]
                            and list(recovered.marks) == x["marks"]
                        )
    assert len(cases) == 372 + doc["observations"]
    return cases


def plans(cases):
    ids = set()
    calls = []
    required = set()
    for (panel, id_), row in cases.items():
        for view in past.VIEWS:
            x = row[view]
            key = tuple(x["runs"]) if x["status"] == "ready" else None
            if key:
                ids.add(key)
                if panel == "document":
                    required.add(key)
            calls.append(
                dict(panel=panel, id=id_, packet=x["packet"], view=view, location=key)
            )
    entries = sorted(ids, key=lambda z: (len(z), z))
    index = {k: i for i, k in enumerate(entries)}
    for v in calls:
        v["location"] = index.get(v["location"])
    return entries, calls, required


def new_response(writer, pipe, reader, keys, mode, save):
    rows = []
    traces = []
    totals = Counter()
    for i in range(0, len(keys), BATCH):
        runs_ = keys[i : i + BATCH]
        lines = list(reader.many([pipe.table.unpack(k) for k in runs_]))
        record = certificate.Record() if mode == "full" else None
        result = write.write(writer, pipe.ink, lines, mode=mode, trace=record)
        if record is not None:
            traces.extend(record.read(result))
        for item in result:
            y = item.record()
            if item.packet:
                assert save(item.packet) == y["packet"]
            totals["actions"] += len(item.actions) + (item.stop == "eos")
            totals[item.stop] += 1
            rows.append(y)
        if i % 160 == 0:
            print(mode, i, len(keys), flush=True)
    return rows, traces, dict(totals)


def archive_controls(keys, required, table, pipe, save):
    stamp = s.prior("outputs")
    previous = {
        tuple(v["runs"]): v["answers"]["write"]
        for v in s.initial.rows(stamp, original.OUTPUT)
    }
    with ZipFile(s.initial.file(stamp, original.GLYPHS)) as z:
        for v in previous.values():
            if v["packet"]:
                assert save(z.read(v["packet"] + ".eqr")) == v["packet"]
    assert previous.keys() <= set(keys)
    absent = [k for k in keys if k not in previous]
    assert all(k in required for k in absent)
    base = original.fetch(s.prior("write"), "write", table).cuda()
    outcomes, cost = original.responses(
        base, table, pipe.ink, None, absent, "write", save
    )
    more = dict(zip(absent, outcomes, strict=True))
    return [previous.get(k, more.get(k)) for k in keys], dict(
        reused=len(previous), additional=len(more), **cost
    )


@torch.inference_mode()
def main(training, capture):
    t, b = s.begin(
        "outputs",
        *BINDINGS,
        c.check(s.path("fit"), training),
        c.check(s.path("camera"), capture),
        c.check(s.A / "theory.md", THEORY),
        s.A / "kernel.json",
        s.initial.path("outputs"),
        s.initial.path("write"),
        gpu=True,
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    doc = s.read("fit", training)
    test = s.read("camera", capture)
    schedule = s.read("course", doc["course"])
    assert (
        test["reservation"] == schedule["reservation"]
        and test["previous"] == s.OLD["inputs"]
    )
    spec = c.read(s.file(s.read("bank", doc["bank"]), bank.FILE))
    table = s.inventory()
    pipe = Input(table)
    cases = verify_inputs(test, pipe)
    keys, routes, required = plans(cases)
    reader = runs.English(spec)
    archive = {}
    paths = []
    counts = []
    costs = {}
    meter = s.earlier.energy.energy()

    def run(out):
        with ZipFile(out, "w", compression=ZIP_STORED) as z:
            save, seen = original.packet_sink(z)
            tick = time.monotonic()
            writer = initialize.restore(spec, s.file(doc, fit.WEIGHTS), "cuda")
            assert preflight.signature(writer) == doc["terminal"]
            torch.cuda.synchronize()
            costs["restore_and_hash_s"] = time.monotonic() - tick
            for mode in MODES[:2]:
                tick = time.monotonic()
                archive[mode], traces, summary = new_response(
                    writer, pipe, reader, keys, mode, save
                )
                paths.extend(traces)
                torch.cuda.synchronize()
                costs[mode] = dict(wall_s=time.monotonic() - tick, **summary)
            del writer
            tick = time.monotonic()
            archive["write"], counts_old = archive_controls(
                keys, required, table, pipe, save
            )
            torch.cuda.synchronize()
            costs["write"] = dict(wall_s=time.monotonic() - tick, **counts_old)
            counts.append(len(seen))

    files = {PACKETS: c.install(s.W / PACKETS, run)}
    assert all(len(archive[k]) == len(keys) for k in MODES) and len(paths) == len(keys)
    checks = []

    def decisions():
        for i, key in enumerate(keys):
            answers = {k: archive[k][i] for k in MODES}
            d = certificate.check(paths[i], answers["full"], answers["generate"])
            checks.append(d)
            yield dict(index=i, runs=key, answers=answers, sensitivity=d)

    files[ANSWERS] = c.rows(s.W / ANSWERS, decisions())
    files[TRACES] = c.rows(
        s.W / TRACES, (dict(index=i, steps=x) for i, x in enumerate(paths))
    )
    files[ADDRESS] = c.rows(s.W / ADDRESS, routes)
    print(len(keys), counts, costs, flush=True)
    s.finish(
        "outputs",
        t,
        b,
        board=meter,
        fit=training,
        camera=capture,
        old=s.OLD["outputs"],
        files=files,
        precision="float32",
        batch=BATCH,
        issued=len(keys),
        calls=len(routes),
        omitted=sum(y["location"] is None for y in routes),
        unique_packets=counts[0],
        costs=costs,
        steps=sum(x["actions"] for x in checks),
        ties=sum(x["ties"] for x in checks),
        mean_radius=mean(x["radius"] for x in checks),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
