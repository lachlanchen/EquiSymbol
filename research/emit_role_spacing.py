"""Apply the trained orientation to the additional local-camera pages."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
import shutil
import numpy as np
from numcodecs import blosc
import torch
import fitz
from radial.ilm import point, orient, paired
from radial.stream_folio import Glyph, Folio
from research import emit_ilm_role as early, replay_ilm_role as prev, audit_ilm_texture as local
from research.ilm_biography_data import read, write, check, sha, pack, unpack

book = early.book
jobs = early.jobs
PUBLIC = early.data.PUBLIC / "spacing"
PRIVATE = early.data.LOCAL / "spacing"
PLAN = PUBLIC / "protocol.md"
FINAL = PUBLIC / "freeze.json"


def config(protocol, source, audit, texture, proof):
    check(sha(PLAN) == protocol, "design")
    r = prev.verified(source, audit)
    t = local.verified(texture, proof)
    check(
        t["config"]["prior"] == r["config"]["prior"] and t["config"]["weight"] == r["config"]["reader"],
        "common reader",
    )
    return dict(
        protocol=protocol,
        source=source,
        audit=audit,
        texture=texture,
        proof=proof,
        code=sha(__file__),
        changed=t["config"]["pages"],
        terminal=r["config"]["terminal"],
        weight=r["config"]["reader"],
    )


def filename(s):
    check(s in early.SPLITS, "split")
    return PRIVATE / (s + ".jsonl.gz")


def archive(n):
    return PRIVATE / (str(n) + ".scores")


def entries(s, cfg):
    spec = local.images.sealed(cfg["changed"])
    for (page, claim, past, alternative), before in zip(
        local.inputs(s, spec), unpack(early.path(s)), strict=True
    ):
        n = page["page"]
        check(before["page"] == n == claim["page"] == alternative["page"] == past["page"], "same page")
        yield page, claim, past, alternative, before


def save_ink(image, boxes, index, out):
    if index == -2 or str(index) in out:
        return
    p, m = divmod(index, 32)
    glyphs = Folio(tuple(Glyph.from_image(image.crop(tuple(map(int, b)))) for b in boxes[p : p + m + 1]))
    check(len(glyphs) == m + 1, "no truncation")
    try:
        parts = [glyphs.framed()]
    except ValueError:
        parts = list(glyphs.pages())
    tags = []
    for payload in parts:
        k = sha256(payload).hexdigest()
        file = PRIVATE / "pixels" / (k + ".png")
        if not file.exists():
            with file.open("xb") as f:
                f.write(payload)
        check(sha(file) == k, "physical response")
        tags.append(k)
    out[str(index)] = dict(visual=glyphs.fingerprint, frames=tags, length=m + 1)


def score(model, worker, x, lines, tape, keys, n, counters, control, alt):
    def gpu(v):
        return torch.as_tensor(v, device=worker.device)[None]

    field = point.Field(gpu(x), gpu(lines))
    encoded = model.field(field)

    def responses(which, out):
        r = {}
        for cut in early.batch(len(x), len(which)):
            q, m = early.matrix(tape, which[cut])
            logits = model.read(encoded, field.lines, point.Request(gpu(q), gpu(m))).logits
            replies = early.old.solutions(logits, field.lines, False)
            for k, item in zip(which[cut], replies, strict=True):
                r[k] = item
            if out is not None:
                raw = logits[0].cpu().numpy()
                check(
                    raw.shape == (len(replies), 2, 32 * len(x) + 1) and raw.dtype == np.float32,
                    "full support",
                )
                early.old.save_array(out, raw)
                counters["potentials"] += raw.size
        return r

    if control:
        earlier = {k: v["independent"] for k, v in alt["answers"].items()}
        check(responses(list(earlier), None) == earlier, "independent response unchanged on local page")
        counters["controls"] += len(earlier)
    with archive(n).open("xb") as f:
        extra = responses(keys, f)
    counters["new"] += len(extra)
    return extra


def run_page(s, record, control, doc, press, worker, model, sensors, counts, roster):
    page, claim, old, alt, origin = record
    n = page["page"]
    receipt = dict(page=n, source=book.code(origin), fixed=book.code(alt))
    counts["pages"] += 1
    counts["logical"] += len(origin["queries"])
    if not claim["changed"]:
        counts["reused"] += len(origin["queries"])
        return receipt
    counts["changed"] += 1
    check(not origin["unavailable"], "layout already admitted")
    x, boxes, lines = local.images.retrieve(s, claim, page)
    unit, _ = book.stored(n, page["file"], training=False)
    people = roster[n]
    queries, tape = early.incoming(unit, page, people, press)
    check(
        queries == origin["queries"] and list(tape) == list(origin["ordered"]),
        "identical question pixels",
    )
    keys = list(origin["fresh"])
    extra = score(model, worker, x, lines, tape, keys, n, counts, control, alt)
    h, valid = orient.features(sensors[0].visual, torch.from_numpy(x))
    values = {}

    def mean(k):
        if k not in values:
            values[k] = orient.mean_at(h, valid, k)
        return values[k]

    check(sha(early.block(n)) == origin["directions"], "unchanged predictor")
    d = torch.from_numpy(np.load(early.block(n), allow_pickle=False))
    ordered = {}
    pixels = {}
    photo = book.optics.original(doc[n - 1]).convert("RGBA")
    check(sha256(photo.tobytes()).hexdigest() == page["photo"], "original")
    for i, k in enumerate(tape):
        r = extra[k] if k in extra else alt["answers"][k]["independent"]
        votes = {}
        for j, (name, head) in enumerate(zip(early.ITEMS, sensors, strict=True)):
            answer = head.choose(d[j, i], r["positions"], mean)
            votes[name] = dict(positions=list(answer.positions), agreement=answer.agreement)
        ordered[k] = votes
        for m in r["positions"]:
            if str(m) not in alt["cells"]:
                save_ink(photo, boxes, m, pixels)
    return dict(
        **receipt, fresh=extra, scores=sha(archive(n)), ordered=ordered, cells=pixels, control=control
    )


@torch.inference_mode()
def run(*pins):
    mark = perf_counter()
    check(__debug__ and not PRIVATE.exists() and not FINAL.exists(), "fresh outputs")
    blosc.set_nthreads(1)
    cfg = config(*pins)
    check(shutil.disk_usage(early.data.LOCAL).free > 40 * 2**30, "private storage")
    (PRIVATE / "pixels").mkdir(parents=True)
    counts = {}
    ledgers = {}
    with jobs.stream_runtime.job(0.43) as worker, fitz.open(book.source.BOOK) as doc:
        check(worker.world == 1, "single device")
        torch.set_float32_matmul_precision("highest")
        start = jobs.prior.corpus.energy(worker.gpus)
        cpu = paired.Reader.load(early.data.WEIGHT, cfg["weight"])
        model = paired.Reader.load(early.data.WEIGHT, cfg["weight"], device=worker.device).model
        sensors = early.sensors(cpu)
        press = book.Press()
        for s in early.SPLITS:
            inp = list(entries(s, cfg))
            changed = [p["page"] for p, c, *_ in inp if c["changed"]]
            check(len(changed) == (30 if s == "dev" else 24), "local count")
            roster = {
                people["page"]: people["cases"]
                for people in book.source.inputs(read(book.READY)["config"]["data"], s)
            }
            c = Counter()
            rows = [
                run_page(
                    s,
                    r,
                    r[0]["page"] in {changed[0], changed[-1]},
                    doc,
                    press,
                    worker,
                    model,
                    sensors,
                    c,
                    roster,
                )
                for r in inp
            ]
            pack(filename(s), rows)
            check(book.code(rows) == book.code(list(unpack(filename(s)))), "round trip")
            ledgers[s] = sha(filename(s))
            counts[s] = c
            print(s, c, flush=True)
        torch.cuda.synchronize()
        end = jobs.prior.corpus.energy(worker.gpus)
        check(cfg == config(*pins), "bindings")
        f = dict(
            config=cfg, counts=counts, ledgers=ledgers, board=[start, end], cost=jobs.prior.guard(mark)
        )
        write(FINAL, f)
        print(sha(FINAL), f["cost"])


def verified(pin):
    check(sha(FINAL) == pin, "joint seal")
    f = read(FINAL)
    c = f["config"]
    check(c == config(*(c[k] for k in ("protocol", "source", "audit", "texture", "proof"))), "release")
    for s in early.SPLITS:
        check(sha(filename(s)) == f["ledgers"][s], "all outputs")
    return f


if __name__ == "__main__":
    run(*sys.argv[1:])
