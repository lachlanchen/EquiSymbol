"""Evaluate sealed question pictures. No answer boxes or ground truth joins."""

from __future__ import annotations
from pathlib import Path
import sys
from time import perf_counter
from collections import Counter
from hashlib import sha256
import shutil
import numpy as np
import torch
import fitz
from numcodecs import blosc
from radial.ilm import paired, orient, relation, point
from radial.stream_folio import Folio, Glyph
from research import train_ilm_role as jobs, emit_ilm_pairs as old
from research.ilm_biography_data import read, write, check, sha, pack, unpack

data = jobs.data
book = data.paper
HERE = data.LOCAL / "emissions"
FINAL = data.PUBLIC / "freeze.json"
SPLITS = ("dev", "test")
METHOD = "independent/independent"
ITEMS = tuple(f"{arm}-{seed}" for seed in data.SEEDS for arm in data.ARMS)


def bind(terminal, base):
    prior = old.verified(base)
    key = data.bindings()[str(data.WEIGHT)]
    check(prior["config"]["streams"] == data.STREAMS and jobs.terminal(terminal), "common optics")
    t = old.train.document("independent", prior["config"]["terminals"][0])
    check(t["weights"] == key, "same weights")
    return dict(
        terminal=terminal,
        prior=base,
        code=sha(Path(__file__)),
        questions=sha(data.FORMS),
        reader=key,
        torch=str(torch.__version__),
        precision="highest",
    )


def path(split):
    check(split in SPLITS, "cohort")
    return HERE / (split + ".jsonl.gz")


def score(n):
    check(isinstance(n, int) and 1 <= n <= 2146, "valid leaf")
    return HERE / (str(n) + ".scores")


def block(n):
    return score(n).with_suffix(".npy")


def inputs(split):
    meta, roster = book.load(data.STREAMS, split)
    source = book.source.inputs(meta["config"]["data"], split)
    for page, people, prior in zip(roster, source, unpack(old.path(split)), strict=True):
        check(
            page["page"] == people["page"] == prior["page"]
            and page["subjects"] == [a["id"] for a in people["cases"]],
            "originals",
        )
        yield page, people["cases"], prior


def questions(press, people):
    forms = read(data.FORMS)
    check(len(forms) == 12, "frozen wording")
    for r in people:
        for k, (lang, a, b) in enumerate(forms):
            for role, form in zip(book.KEYS, (a, b), strict=True):
                text = form.format(r["query"])
                ref = dict(id=r["id"], role=role, form=k + 10, view="present")
                if len(text) > relation.MAX_QUERY:
                    yield dict(**ref, query=None), None
                    continue
                q, digest = press(text)
                yield dict(**ref, query=digest), q


def incoming(item, page, people, press):
    rows = []
    tape = {}
    for j, q in enumerate(page["queries"]):
        rows.append(q)
        if item:
            pixels = item.prompts[j, : item.sizes[j]]
            check(np.array_equal(tape.setdefault(q["query"], pixels), pixels), "prompt alias")
    for q, pixels in questions(press, people):
        rows.append(q)
        if pixels is not None:
            check(np.array_equal(tape.setdefault(q["query"], pixels), pixels), "new prompt alias")
    return rows, tape


def picture(image, boxes, k, pixels, earlier):
    if k == -2 or str(k) in pixels or str(k) in earlier:
        return
    i, n = point.decode(k)
    f = Folio(tuple(Glyph.from_image(image.crop(tuple(map(int, b)))) for b in boxes[i : i + n]))
    check(len(f) == n, "complete")
    try:
        frames = [f.framed()]
    except ValueError:
        frames = list(f.pages())
    ids = []
    for raw in frames:
        key = sha256(raw).hexdigest()
        p = HERE / "pixels" / (key + ".png")
        if not p.exists():
            p.write_bytes(raw)
        check(sha(p) == key, "ink")
        ids.append(key)
    pixels[str(k)] = dict(visual=f.fingerprint, frames=ids, length=n)


def names(rows):
    return list(dict.fromkeys(q["query"] for q in rows if q["query"] is not None))


def matrix(tape, keys):
    lens = np.array([len(tape[k]) for k in keys], np.int32)
    allq = np.zeros((len(keys), int(lens.max()), book.ink.SIZE), np.uint8)
    for i, k in enumerate(keys):
        allq[i, : lens[i]] = tape[k]
    return allq, lens


def batch(n, amount):
    size = min(8, max(1, 32768 // n))
    for i in range(0, amount, size):
        yield slice(i, min(i + size, amount))


def serve(model, item, tape, keys, leaf, counts, where):
    def gpu(x):
        return torch.as_tensor(x, device=where)[None]

    field = point.Field(gpu(item.page), gpu(item.lines))
    view = model.field(field)
    output = {}
    with score(leaf).open("xb") as f:
        for js in batch(len(item.page), len(keys)):
            pictures, width = matrix(tape, keys[js])
            request = point.Request(gpu(pictures), gpu(width))
            logits = model.read(view, field.lines, request).logits
            ans = old.solutions(logits, field.lines, False)
            for k, r in zip(keys[js], ans, strict=True):
                output[k] = r
            raw = logits[0].cpu().numpy()
            check(
                raw.dtype == np.float32 and raw.shape == (len(ans), 2, len(item.page) * 32 + 1), "scores"
            )
            counts["potentials"] += raw.size
            old.save_array(f, raw)
    counts["new_calls"] += len(output)
    counts["storage"] += score(leaf).stat().st_size
    return output


def directions(keys, tape, laws, eye):
    x, n = matrix(tape, keys)
    h = orient.local_features(eye, torch.from_numpy(x))
    return torch.stack([m.compass(h, torch.from_numpy(n)) for m in laws])


def sensors(reader):
    result = read(jobs.FIT)
    models = []
    for name, arm in zip(ITEMS, result["runs"], strict=True):
        check(name == f"{arm['arm']}-{arm['seed']}", "arm")
        models.append(orient.Orient.load(reader, jobs.location(arm["seed"], arm["arm"]), arm["weights"]))
    return models


def page(original, people, prior, press, model, variants, where, doc, counts):
    n = original["page"]
    counts["pages"] += 1
    if not original["file"]:
        req, _ = incoming(None, original, people, press)
        counts["capacity"] += len(req)
        return dict(page=n, prior=book.code(prior), queries=req, unavailable=True)
    item, boxes = book.stored(n, original["file"], training=False)
    rows, tape = incoming(item, original, people, press)
    keys = names(rows)
    new = [k for k in keys if k not in prior["answers"]]
    fresh = serve(model, item, tape, new, n, counts, where)
    merged = {k: v[METHOD] for k, v in prior["answers"].items()}
    merged.update(fresh)
    check(set(keys) == set(merged), "all questions")
    counts.update(logical=len(rows), physical=len(keys), capacity=sum(r["query"] is None for r in rows))
    visual = variants[0].visual
    preds = directions(keys, tape, variants, visual)
    h, v = orient.features(visual, torch.from_numpy(item.page))
    cache = {}

    def collect(k):
        if k not in cache:
            cache[k] = orient.mean_at(h, v, k)
        return cache[k]

    rec = {}
    image = book.optics.original(doc[n - 1]).convert("RGBA")
    check(sha256(image.tobytes()).hexdigest() == original["photo"], "original page")
    cells = {}
    for i, k in enumerate(keys):
        hit = merged[k]
        check(hit["stop"] == "complete", "existing response")
        raw = hit["positions"]
        for p in raw:
            picture(image, boxes, p, cells, prior["cells"])
        record = {}
        for j, (name, variant) in enumerate(zip(ITEMS, variants, strict=True)):
            pos = variant.choose(preds[j, i], raw, collect)
            record[name] = dict(agreement=pos.agreement, positions=list(pos.positions))
        rec[k] = record
    counts["targets"] += len(cells)
    with block(n).open("xb") as f:
        np.save(f, preds.numpy(), allow_pickle=False)
    return dict(
        page=n,
        prior=book.code(prior),
        queries=rows,
        cells=cells,
        fresh=fresh,
        scores=sha(score(n)),
        directions=sha(block(n)),
        ordered=rec,
        unavailable=False,
    )


@torch.inference_mode()
def run(terminal, base):
    now = perf_counter()
    check(__debug__ and not FINAL.exists() and not HERE.exists(), "new release")
    blosc.set_nthreads(1)
    cfg = bind(terminal, base)
    check(shutil.disk_usage(data.LOCAL).free > 90 * 2**30, "private space")
    ledgers = {}
    counts = {}
    (HERE / "pixels").mkdir(parents=True)
    with jobs.stream_runtime.job(0.47) as worker, fitz.open(book.source.BOOK) as doc:
        check(worker.world == 1, "one GPU")
        torch.set_float32_matmul_precision("highest")
        before = jobs.prior.corpus.energy(worker.gpus)
        cpu = paired.Reader.load(data.WEIGHT, cfg["reader"])
        model = paired.Reader.load(data.WEIGHT, cfg["reader"], device=worker.device).model
        variants = sensors(cpu)
        press = book.Press()
        for s in SPLITS:
            output = []
            part = Counter()
            for p, people, history in inputs(s):
                output.append(page(p, people, history, press, model, variants, worker.device, doc, part))
                if len(output) % 30 == 0:
                    print(s, len(output), part["new_calls"], round(perf_counter() - now, 2), flush=True)
            pack(path(s), output)
            check(book.code(list(unpack(path(s)))) == book.code(output), "round trip")
            ledgers[s] = sha(path(s))
            counts[s] = dict(part)
        torch.cuda.synchronize()
        final = jobs.prior.corpus.energy(worker.gpus)
        check(cfg == bind(terminal, base), "same release")
        info = dict(
            config=cfg, ledgers=ledgers, counts=counts, board=[before, final], cost=jobs.prior.guard(now)
        )
        write(FINAL, info)
    print(sha(FINAL), counts, info["cost"])


def verified(pin):
    check(sha(FINAL) == pin, "emissions")
    f = read(FINAL)
    cfg = f["config"]
    check(cfg == bind(cfg["terminal"], cfg["prior"]), "bound code")
    for split in SPLITS:
        check(f["ledgers"][split] == sha(path(split)), "all pages")
    return f


if __name__ == "__main__":
    run(*sys.argv[1:])
