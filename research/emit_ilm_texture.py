"""Frozen-reader texture intervention. Archive new potentials only where necessary."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import sys
import shutil
import fitz
import numpy as np
from numcodecs import blosc
import torch
from safetensors.torch import load_file
from radial.ilm import point, relation
from radial.stream_folio import Glyph, Folio
from research import emit_ilm_pairs as base, ilm_texture_pages as images
from research.ilm_biography_data import check, read, write, sha, pack, unpack

HERE = images.ROOT / "predictions"
FINAL = images.HOME / "freeze.json"
course = images.pages


def path(split):
    check(split in images.TEST, "subset")
    return HERE / (split + ".jsonl.gz")


def scores(n):
    check(isinstance(n, int) and 1 <= n <= 2146, "leaf")
    return HERE / (str(n) + ".scores")


def bindings(pin):
    cfg = images.sealed(pin)
    original = base.verified(cfg["original"])
    k = cfg["selected"].split("/")[0]
    which = course.MODES.index(k)
    report = base.train.document(k, original["config"]["terminals"][which])
    return dict(
        pages=pin,
        prior=cfg["original"],
        selected=cfg["selected"],
        fit=k,
        weight=report["weights"],
        program=sha(Path(__file__)),
        precision="float32/highest",
        torch=str(torch.__version__),
    )


def picture(src, boxes, index, dest):
    if index == -2 or str(index) in dest:
        return
    i, n = point.decode(index)
    visual = Folio(tuple(Glyph.from_image(src.crop(tuple(b))) for b in boxes[i : i + n].tolist()))
    check(len(visual) == n, "complete mark")
    try:
        pieces = [visual.framed()]
    except ValueError:
        pieces = list(visual.pages())
    parts = []
    for block in pieces:
        tag = sha256(block).hexdigest()
        f = HERE / "pixels" / (tag + ".png")
        if not f.exists():
            with f.open("xb") as stream:
                stream.write(block)
        check(sha(f) == tag, "frame")
        parts.append(tag)
    dest[str(index)] = dict(length=n, frames=parts, visual=visual.fingerprint)


def original(record, training):
    return {
        k: {d: answer[training + "/" + d] for d in course.MODES}
        for k, answer in record["answers"].items()
    }


def control_delta(ref, alt):
    """Identical raw inputs and winners. CUDA scatter_add may reassociate marginals."""
    check(ref.keys() == alt.keys(), "control inputs")
    worst = Counter()
    for k in ref:
        check(ref[k].keys() == alt[k].keys(), "both decoders")
        for mode, old in ref[k].items():
            new = alt[k][mode]
            check(old.keys() == new.keys(), "complete measures")
            for key, value in old.items():
                if key in ("log_probability", "probabilities", "absence") and mode == "grouped":
                    expected, actual = np.asarray(value, dtype=float), np.asarray(new[key], dtype=float)
                    check(expected.shape == actual.shape, "same channels")
                    d = float(np.abs(expected - actual).max())
                    check(d < 3e-4, "group sum " + key)
                    worst[key] = max(worst[key], d)
                else:
                    check(value == new[key], "unchanged " + mode + " " + key)
    return dict(worst)


@torch.inference_mode()
def page(split, old, claims, record, method, model, gpu, doc, counts, timing):
    num = old["page"]
    check(num == claims["page"] == record["page"] and claims["initial"] == old["file"], "same leaf")
    counts["pages"] += 1
    counts["requests"] += len(old["queries"])
    if not any((claims["changed"], claims.get("control"))):
        check(claims["n"] == old["n"] and claims["source"] == old["source"], "unchanged")
        counts["reused"] += len(old["queries"])
        return dict(page=num, prior=course.code(record))
    t = perf_counter()
    x, boxes, lines = images.retrieve(split, claims, old)
    item, _ = course.stored(num, old["file"], training=False)
    qs = old["queries"]
    photo = course.optics.original(doc[num - 1]).convert("RGBA")
    check(course.optics.digest(photo.tobytes()) == claims["image"], "original")
    field = point.Field(gpu(x), gpu(lines))
    torch.cuda.synchronize()
    timing["input"] += perf_counter() - t
    t = perf_counter()
    eye = model.field(field)
    torch.cuda.synchronize()
    timing["encoding"] += perf_counter() - t
    file = scores(num)
    answers = {}
    with file.open("xb") as out:
        for js in base.batches(qs, len(x)):
            t = perf_counter()
            lengths = item.sizes[js]
            request = point.Request(gpu(item.prompts[js, : int(lengths.max())]), gpu(lengths))
            logits = model.read(eye, field.lines, request).logits
            torch.cuda.synchronize()
            timing["question"] += perf_counter() - t
            t = perf_counter()
            values = {
                mode: base.solutions(logits, field.lines, mode == "grouped") for mode in course.MODES
            }
            for i, j in enumerate(js):
                answers[qs[j]["query"]] = {mode: v[i] for mode, v in values.items()}
            timing["decode"] += perf_counter() - t
            t = perf_counter()
            raw = logits[0].cpu().numpy()
            check(
                raw.shape == (len(js), 2, 32 * len(x) + 1) and raw.dtype == np.float32,
                "full real scores",
            )
            base.save_array(out, raw)
            timing["store"] += perf_counter() - t
            counts["scores"] += raw.size
    t = perf_counter()
    check(len(answers) == len(base.single(qs)), "all responses")
    counts.update(physical=len(answers), logical=len(qs), bytes=file.stat().st_size)
    pixels = {}
    for arm in answers.values():
        for r in arm.values():
            for address in r["positions"]:
                picture(photo, boxes, address, pixels)
    digest = sha(file)
    if claims.get("control"):
        check(not claims["changed"] and digest == record["scores"][method], "identical raw values")
        print("unchanged", split, num, control_delta(original(record, method), answers), flush=True)
        check(all(record["cells"][k] == v for k, v in pixels.items()), "same control pixels")
        counts["control"] += 1
        counts["same_logits_file"] += int(digest == record["scores"][method])
    counts["unique_intervals"] += len(pixels)
    timing["pixels"] += perf_counter() - t
    return dict(page=num, answers=answers, cells=pixels, scores=digest)


def run(pin):
    start = perf_counter()
    check(__debug__ and not FINAL.exists() and not HERE.exists(), "new freeze")
    blosc.set_nthreads(1)
    bind = bindings(pin)
    selected = bind["fit"]
    marks = images.sealed(pin)
    inputs = {}
    cap = 0
    for split in images.TEST:
        _, old = course.load(marks["streams"], split)
        claims = list(unpack(images.paths(split)))
        inputs[split] = old, claims
        cap += sum(
            len(base.single(p["queries"])) * (32 * r["n"] + 1) * 8
            for p, r in zip(old, claims, strict=True)
            if r["changed"] or r.get("control")
        )
    check(shutil.disk_usage(images.ROOT).free > cap + (40 << 30), "disk headroom")
    with base.train.stream_runtime.job(0.54) as owner, fitz.open(course.source.BOOK) as doc:
        check(owner.world == 1, "one device")
        torch.set_float32_matmul_precision("highest")
        before = base.train.corpus.energy(owner.gpus)
        model = relation.Relation()
        weight = base.train.locations(selected)[1] / "weights.safetensors"
        check(sha(weight) == bind["weight"], "authentic model")
        model.load_state_dict(load_file(str(weight)), strict=True)
        model.to(owner.device).eval()

        def gpu(z):
            return torch.as_tensor(z, device=owner.device)[None]

        (HERE / "pixels").mkdir(exist_ok=False, parents=True)
        receipts = {}
        timing = Counter()
        for split, (old, claims) in inputs.items():
            counts = Counter()
            logs = []
            for i, (p, c, r) in enumerate(zip(old, claims, unpack(base.path(split)), strict=True), 1):
                logs.append(page(split, p, c, r, selected, model, gpu, doc, counts, timing))
                if i % 40 == 0:
                    print(split, i, counts["logical"], round(perf_counter() - start, 2), flush=True)
            check(
                counts["control"] == 1 and counts["reused"] + counts["logical"] == counts["requests"],
                "roster",
            )
            pack(path(split), logs)
            check(list(unpack(path(split))) == logs, "replay")
            receipts[split] = dict(counts=counts, ledger=sha(path(split)))
        after = base.train.corpus.energy(owner.gpus)
        check(bind == bindings(pin), "input hashes")
        receipt = dict(
            config=bind,
            splits=receipts,
            cost=base.train.guard(start),
            timing=timing,
            board=[before, after],
        )
        write(FINAL, receipt)
        print(sha(FINAL), receipt["cost"])


def verified(pin):
    check(pin and sha(FINAL) == pin, "output seal")
    x = read(FINAL)
    check(x["config"] == bindings(x["config"]["pages"]), "settings")
    for s in images.TEST:
        check(x["splits"][s]["ledger"] == sha(path(s)), "decodes")
    return x


if __name__ == "__main__":
    run(*sys.argv[1:])
