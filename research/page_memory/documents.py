"""Freeze all scan replies before any new comparison to reference text.

Untimed predictions reuse authenticated observations from the identical scanner.
The three clock passes take fresh original bytes with all preprocessing included.
"""

from __future__ import annotations

from collections import Counter
import gc
import os
import sys
from time import perf_counter
import torch

from research.document_reading import seal, inference as doc, witness, enroll as e
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.one_field import common as c, records, documents as prior_outputs
from research.question_change import paths as d
from equisymbol.field_system import View
from . import prepare as a, release
from .release import ARMS
from hashlib import sha256
from research.emit_stream_glance import serialize

OUT = a.PUBLIC / "documents.json"
ROOT = a.PRIVATE / "documents"
ANSWERS = ROOT / "answers.gz"
CLOCK = ROOT / "timing.gz"
IMAGES = ROOT / "marks.zip"
FILES = (ANSWERS, CLOCK, IMAGES)
SOURCES = (
    "research/page_memory/documents.py",
    "research/one_field/documents.py",
    "research/one_field/records.py",
    "research/document_reading/seal.py",
    "research/document_reading/witness.py",
    "research/document_reading/inference.py",
    "research/emit_stream_glance.py",
)


measures = prior_outputs.measures


def binding(compiled, prior):
    pack = release.verify(compiled)
    origin = seal.check(prior)["binding"]
    adapter = d.read(release.document.OUT, pack["bindings"]["inputs"][1])
    assert origin["bundle"] == adapter["bindings"]["scan"]
    return dict(
        plan=a.RULE,
        model=compiled,
        prior=prior,
        pages=origin["roster"],
        repeat=3,
        sealed=origin["pins"][0],
        code={k: sha(k) for k in SOURCES},
    )


def channels(arm):
    if arm not in ARMS:
        raise ValueError("Unknown memory")
    return (arm, "erased", "exchange") if arm == "page" else (arm,)


def record(result, storage):
    # The earlier serializer handles intervals inside one 960-mark field.
    if result["camera"] != "lines" or result["status"] != "ok" or result["end"] <= 960:
        return records.record(result, storage)
    n = result["end"] - result["start"]
    assert 0 < n <= 96 and n == len(result["locations"]) and result["stop"] == "interval"
    ans = {k: v for k, v in result.items() if k not in ("original", "visual")}
    for key in ("original", "visual"):
        raw = result[key]
        assert len(raw) == n
        ans[key] = storage.glyphs(raw)
        ans[key + "_flow"] = sha256(serialize(raw)).hexdigest()
    return ans


def predictions(net, store, expected, raw, q, *, intended, sheet=None, erase=False):
    # The other camera is a recorded diagnostic only, never an answer fallback.
    def call(camera):
        src = sheet if camera == "scan" and sheet is not None else raw
        x = net.read_view(q, View(camera, src, expected["logit"]), erased=erase)
        return record(x, store)

    answer = call(expected["camera"])
    assert all(answer[k] == v for k, v in expected.items())
    responses = dict(auto=answer)
    if expected["camera"] != intended:
        responses["prescribed"] = call(intended)
    return responses


def outputs(model, arm, items, pictures, layouts, t):
    rows, blobs, original = items[:3]
    groups = doc.index(rows)
    results = [None] * e.N
    roster = channels(arm)
    for j, (pid, subset) in enumerate(groups.items(), 1):
        donor = subset[0]["donor"]
        use = (pid, donor) if "exchange" in roster else (pid,)
        monitored = {}
        for address in use:
            source = blobs[address]
            if address not in layouts:
                layouts[address] = records.route(source, model)
            # Use the identical optical observations for both signatures.
            monitored[address] = doc.reconstruct(source, original[address])
        if subset[0]["pixels"] != original[pid]["pixels"]:
            raise ValueError("Image digest changed")
        for r in subset:
            i = r["index"]
            assert results[i] is None and r["donor"] == donor and pid != donor
            assert r["query"] == doc.plane.signature(doc.plane.picture_query(r["question"]))
            choices = {}
            for name in roster:
                key = donor if name == "exchange" else pid
                choices[name] = predictions(
                    model,
                    pictures,
                    layouts[key],
                    blobs[key],
                    r["question"],
                    intended="scan",
                    sheet=monitored[key],
                    erase=name == "erased",
                )
            results[i] = choices
        if j % 128 == 0:
            print(
                "pages",
                arm,
                j,
                len(groups),
                round(perf_counter() - t, 1),
                c.device_cost(t, 5400)["allocated"],
                flush=True,
            )
    assert len(results) == e.N and None not in results
    return results


def timed(model, targets, raw, pictures, run, t):
    # Use the published order. The complete validation pass provides warm-up.
    records_out = []
    boundaries = []
    for sweep in range(3):
        begin = energy(run.gpus)
        batch = []
        for q in targets:
            result, duration = records.timed(model, q["question"], raw[q["page"]])
            batch.append((q["index"], q["timing"], duration, result))
        boundaries.append([begin, energy(run.gpus)])
        for i, ordinal, ns, r in batch:
            records_out.append(
                dict(index=i, timing=ordinal, sweep=sweep, ns=ns, reply=record(r, pictures))
            )
        print("serial scan pass", sweep, sum(v[2] for v in batch) / 1e9, flush=True)
        c.device_cost(t, 5400)
    assert len(records_out) == 3 * e.PANELS
    return records_out, boundaries


def compare(rows, times):
    counts = Counter()
    core = Counter()
    n_forced = Counter()
    answered = Counter()
    for row in rows:
        assert set(row["outputs"]) == {"page", "local", "erased", "exchange"}
        for name, v in row["outputs"].items():
            assert v["auto"]["camera"] == ("scan" if "prescribed" not in v else "lines")
            assert records.programmed(v)["camera"] == "scan"
            counts[name] += 1
            n_forced[name] += int("prescribed" in v)
            answered[name] += int(v["auto"]["status"] == "ok")
    assert set(counts.values()) == {e.N} and len(times) == 3 * e.PANELS
    for t in times:
        a = rows[t["index"]]["outputs"]["page"]["auto"]
        b = t["reply"]
        core["identical"] += int(a == b)
        core["answer"] += int(doc.outcome(a) == doc.outcome(b))
        core["text"] += int(a["text"] == b["text"])
        core["camera"] += int(a["camera"] == b["camera"])
        core["physical"] += int(
            a.get("original") == b.get("original") and a.get("visual") == b.get("visual")
        )
    return dict(
        natural=dict(counts),
        additional=dict(n_forced),
        answered=dict(answered),
        timed=len(times),
        agreement=dict(core),
    )


def saved(pin):
    if not pin or not __debug__ or sha(OUT) != pin:
        raise ValueError("Require authenticated scan predictions")
    x = read(OUT)
    b = x["bindings"]
    if (
        not x["complete"]
        or binding(b["model"], b["prior"]) != b
        or x["files"] != {f.name: sha(f) for f in FILES}
    ):
        raise ValueError("Incomplete document experiment")
    a, h = [list(load_rows(f, x["files"][f.name])) for f in (ANSWERS, CLOCK)]
    assert x["counts"] == compare(a, h)
    return x, a, h


def main(compiled, prior):
    os.umask(0o077)
    _, t = c.setup([OUT, *FILES], cpu=False)
    b = binding(compiled, prior)
    package = read(release.OUT)
    items = seal.products(read(seal.OUT)["binding"])
    rows, blobs = items[:2]
    work = [
        dict(index=r["index"], id=r["id"], page=r["page"], donor=r["donor"], outputs={}) for r in rows
    ]
    layouts = {}
    with job(0.73) as run:
        assert run.world == 1
        meters = {}
        before = energy(run.gpus)
        body = None
        with witness.Store(IMAGES, True) as images:
            for arm in ARMS:
                gc.collect()
                torch.cuda.empty_cache()
                start = perf_counter()
                model = release.restore(package, arm, run.device, capture=True)
                torch.cuda.synchronize(run.device)
                load = perf_counter() - start
                inventory = model.inventory()
                if body is None:
                    body = model.scans.initial.clone()
                assert torch.equal(body, model.scans.initial)
                assert doc.rel.o.digest(body) == read(doc.rel.OUT)["models"]["spatial"]["observations"]
                begin = energy(run.gpus)
                ready = perf_counter()
                output = outputs(model, arm, items, images, layouts, t)
                torch.cuda.synchronize(run.device)
                elapsed = perf_counter() - ready
                meters[arm] = dict(
                    restore=load, seconds=elapsed, inventory=inventory, board=[begin, energy(run.gpus)]
                )
                for row, pred in zip(work, output, strict=True):
                    assert not row["outputs"].keys() & pred.keys()
                    row["outputs"].update(pred)
                if arm == "page":
                    serial, panels = timed(model, e.selected(rows), blobs, images, run, t)
                del output, model
        last = energy(run.gpus)
        assert len(layouts) == len(blobs)
        for file, seq in ((ANSWERS, work), (CLOCK, serial)):
            assert list(load_rows(file, save_rows(file, seq))) == seq
        counts = compare(work, serial)
        stats = measures(rows, layouts)
        write(
            OUT,
            dict(
                bindings=b,
                counts=counts,
                layout=stats,
                models=meters,
                board=[before, last],
                serial=panels,
                cost=c.device_cost(t, 5400),
                files={f.name: sha(f) for f in FILES},
                complete=True,
            ),
        )
        print("terminal documents", stats["recognized"], stats["images"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
