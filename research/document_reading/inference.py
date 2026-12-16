"""Generate answers to the entire validation set with no reference join or candidate list."""

from __future__ import annotations
from collections import Counter, defaultdict
import os
import sys
from time import perf_counter, perf_counter_ns
import torch

from equisymbol import scan as api, scan_plane as plane, scan_pixels as px
from research.stream_runtime import job
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.train_stream_corpus import energy
from research.glyph_law.inputs import bounds
from . import enroll as e, archives as a, release as rel, selector, align, larger, witness

METHODS = ("original", "flat", "spatial", "erase", "exchange")
ALL = a.PUBLIC / "native.json"
CLOCK = a.PUBLIC / "cold-pages.json"
PAGES = a.PRIVATE / "camera.jsonl.gz"
ANSWERS = a.PRIVATE / "answers.jsonl.gz"
GLYPHS = a.PRIVATE / "glyphs.zip"
QUICK = a.PRIVATE / "fresh.jsonl.gz"
PIXELS = a.PRIVATE / "fresh.zip"
FILES = (
    "research/document_reading/inference.py",
    "research/document_reading/witness.py",
    "research/document_reading/align.py",
    "research/document_reading/enroll.py",
    "research/document_reading/larger.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "research/stream_exam_kit.py",
)


def binding(pin, requests):
    meta = rel.check(pin)
    roster = meta["binding"]["pins"][0]
    q = read(larger.REQUESTS)
    if (
        not requests
        or sha(larger.REQUESTS) != requests
        or q["binding"] != larger.identity(roster)
        or q["sha256"] != sha(larger.INPUT)
        or not q["complete"]
    ):
        raise ValueError("Missing comparator plan")
    return dict(
        roster=roster,
        bundle=pin,
        requests=requests,
        code={f: sha(f) for f in FILES},
        manifest={k: v["sha256"] for k, v in meta["models"].items()},
        interaction=meta["binding"]["pins"][3],
        seed=e.SEED,
    )


def index(rows):
    links = defaultdict(list)
    for x in rows:
        links[x["page"]].append(x)
    return links


def camera(page, stream):
    raw = None if stream.words is None else align.arrays(stream.words)
    return dict(
        page=page,
        shape=list(stream.ink.shape),
        pixels=px.fingerprint(stream.ink),
        length=len(stream),
        failure=stream.failure,
        observations=raw,
    )


def reconstruct(data, m):
    ink = px.picture(data)
    if m["observations"] is None:
        s = api.Sheet(ink, None, None, failure="overflow")
    else:
        s = api.Sheet.image(ink, align.restore(m["observations"]))
    if camera(m["page"], s) != m:
        raise ValueError("Changed visual observations or scan")
    return s


def outcome(m):
    return {k: v for k, v in m.items() if k not in ("score", "probability")}


def count(rows):
    c = {}
    for name in METHODS:
        seq = [r["outputs"][name] for r in rows]
        c[name] = dict(
            count=len(seq),
            status=dict(Counter(x["status"] for x in seq)),
            glyphs=sum(len(x["text"]) for x in seq),
            unknown=sum(len(x.get("unknown", ())) for x in seq),
            windows=sum(x.get("windows", 0) for x in seq),
            multi=sum(x.get("windows", 0) > 1 for x in seq),
        )
    return c


def compare(obs, clock):
    native = {x["index"]: x["outputs"]["spatial"] for x in obs}
    if len(clock) != e.PANELS or len(native) != e.N:
        raise ValueError("Invalid comparison group")
    original = [native[x["index"]] for x in clock]
    actual = [x["reply"] for x in clock]
    return dict(
        whole=sum(a == b for a, b in zip(original, actual, strict=True)),
        answer=sum(outcome(a) == outcome(b) for a, b in zip(original, actual, strict=True)),
        original=sum(
            a.get("original") == b.get("original") for a, b in zip(original, actual, strict=True)
        ),
        text=sum(a["text"] == b["text"] for a, b in zip(original, actual, strict=True)),
    )


def verified(pin, where=ALL):
    if where not in (ALL, CLOCK) or not pin or sha(where) != pin:
        raise ValueError("Require an authenticated generation")
    info = read(where)
    b = info["binding"]
    if b != binding(b["bundle"], b["requests"]) or not info["complete"]:
        raise ValueError("Incomplete collection")
    paths = (PAGES, ANSWERS, GLYPHS) if where == ALL else (QUICK, PIXELS)
    if {f.name: sha(f) for f in paths} != info["files"]:
        raise ValueError("Changed private answers")
    return info


def init_models(b, device):
    main = api.ScanReader.load(rel.header("spatial"), b["manifest"]["spatial"], device=device)
    alt = api.ScanReader.load(rel.header("flat"), b["manifest"]["flat"], device=device)
    original, reader = selector.replay("original", b["interaction"], device)
    first = api.ScanReader(original, reader.eye, main.detector, main.camera, main.directions)
    if not torch.equal(main.initial, first.initial) or not torch.equal(main.initial, alt.initial):
        raise ValueError("Eye changes across arms")
    return dict(original=first, flat=alt, spatial=main)


def ask_all(b, models, rows, blobs, gpus, start):
    main = models["spatial"]
    groups = index(rows)
    start_model = perf_counter()
    before = energy(gpus)
    seen = []
    for pid, r in groups.items():
        sheet = main.scan(blobs[pid])
        obj = camera(pid, sheet)
        if r[0]["pixels"] != obj["pixels"]:
            raise ValueError("Source identity")
        seen.append(obj)
    cells = save_rows(PAGES, seen)
    cache = {c["page"]: c for c in seen}
    torch.cuda.synchronize()
    recognized = perf_counter() - start_model
    print("images", len(seen), round(recognized, 2), flush=True)
    power = energy(gpus)
    out = [None] * len(rows)
    n = 0
    with witness.Store(GLYPHS, True) as pictures:
        for j, (pid, subset) in enumerate(groups.items(), 1):
            donor = subset[0]["donor"]
            sheets = [reconstruct(blobs[k], cache[k]) for k in (pid, donor)]
            for r in subset:
                if out[r["index"]] is not None or r["donor"] != donor:
                    raise ValueError("Broken page group")
                query = api.Sheet.stream(r["question"])
                if plane.signature(query.supplied) != r["query"] or len(query) != r["length"]:
                    raise ValueError("Inconsistent question printing")
                choices = {}
                for name in METHODS:
                    model = models.get(name, main)
                    result = model.ask(query, sheets[int(name == "exchange")], erased=name == "erase")
                    choices[name] = pictures.record(result)
                    n += 1
                out[r["index"]] = dict(
                    index=r["index"], id=r["id"], source=pid, donor=donor, outputs=choices
                )
            if j % 32 == 0:
                print(
                    "documents",
                    j,
                    n,
                    round(perf_counter() - start_model, 2),
                    larger.guard(start)["allocated"],
                    flush=True,
                )
    last = energy(gpus)
    if n != len(METHODS) * e.N or any(x is None for x in out):
        raise ValueError("Partial emission")
    answers = save_rows(ANSWERS, out)
    if list(load_rows(ANSWERS, answers)) != out:
        raise ValueError("Did not preserve every response")
    return dict(
        files={PAGES.name: cells, ANSWERS.name: answers, GLYPHS.name: sha(GLYPHS)},
        counts=count(out),
        pages=len(cache),
        questions=len(out),
        calls=n,
        energy=[before, power, last],
        measured_detection=recognized,
        elapsed=perf_counter() - start_model,
    )


def all_pages(bundle, requests):
    start = perf_counter()
    os.umask(0o077)
    bounds(20, True)
    if any(f.exists() for f in (PAGES, ANSWERS, GLYPHS, ALL)):
        raise FileExistsError("Preserve earlier outputs")
    b = binding(bundle, requests)
    rows, pages = e.originals(b["roster"])
    with job(0.84) as run:
        if run.world != 1:
            raise ValueError("One device required")
        t = perf_counter()
        models = init_models(b, run.device)
        torch.cuda.synchronize()
        load = perf_counter() - t
        result = ask_all(b, models, rows, pages, run.gpus, start)
        write(
            ALL,
            dict(
                binding=b,
                models={k: item.inventory() for k, item in models.items()},
                cost=larger.guard(start),
                load=load,
                complete=True,
                **result,
            ),
        )
        print("terminal", sha(ALL), flush=True)


def first_calls(bundle, native):
    start = perf_counter()
    os.umask(0o077)
    bounds(20, True)
    if any(f.exists() for f in (QUICK, PIXELS, CLOCK)):
        raise FileExistsError("Keep first native times")
    registered = verified(native)
    b = registered["binding"]
    if b["bundle"] != bundle:
        raise ValueError("Changed scan reader")
    rows, pages = e.originals(b["roster"])
    with job(0.84) as run:
        if run.world != 1:
            raise ValueError("One device required")
        power = [energy(run.gpus)]
        t = perf_counter()
        model = api.ScanReader.load(rel.header("spatial"), b["manifest"]["spatial"], device=run.device)
        torch.cuda.synchronize()
        load = perf_counter() - t
        power.append(energy(run.gpus))
        measured = []
        for r in e.selected(rows):
            source = pages[r["page"]]
            question = r["question"]
            torch.cuda.synchronize()
            tick = perf_counter_ns()
            sheet = model.scan(source)
            output = model.ask(question, sheet)
            torch.cuda.synchronize()
            elapsed = perf_counter_ns() - tick
            measured.append((r, output, elapsed, camera(r["page"], sheet)))
        power.append(energy(run.gpus))
        result = []
        with witness.Store(PIXELS, True) as pics:
            for r, reply, ns, opt in measured:
                result.append(
                    dict(
                        timing=r["timing"],
                        index=r["index"],
                        id=r["id"],
                        ns=ns,
                        optical=opt,
                        reply=pics.record(reply),
                    )
                )
        proof = save_rows(QUICK, result)
        if list(load_rows(QUICK, proof)) != result:
            raise ValueError("Fresh readback failed")
        calls = list(load_rows(ANSWERS, registered["files"][ANSWERS.name]))
        published = dict(
            binding=b,
            original=native,
            energy=power,
            load=load,
            files={QUICK.name: proof, PIXELS.name: sha(PIXELS)},
            fresh=larger.durations(result),
            counts=compare(calls, result),
            inventory=model.inventory(),
            cost=larger.guard(start),
            complete=True,
        )
        write(CLOCK, published)
        print("terminal", sha(CLOCK), published["counts"], flush=True)


if __name__ == "__main__":
    {"all": all_pages, "clock": first_calls}[sys.argv[1]](*sys.argv[2:])
