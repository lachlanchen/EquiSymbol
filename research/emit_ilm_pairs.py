"""Freeze both independent and linked outputs before using any held rectangles."""

from __future__ import annotations
from collections import Counter
import shutil
from pathlib import Path
from hashlib import sha256
import struct
import sys
from time import perf_counter

import fitz
import numpy as np
import numcodecs
from numcodecs import Blosc, blosc
import torch
from safetensors.torch import load_file
from radial import stream_folio
from radial.stream_folio import Folio, Glyph
from radial.ilm import point, relation, binding
from research import train_ilm_pairs as train, ilm_pair_pages as data
from research.ilm_biography_data import check, sha, read, write, pack, unpack

HOME = data.PUBLIC
OUTPUT = data.DIRECTORY / "answers"
FINAL = HOME / "freeze.json"
VIEWS = ("dev", "test")
CLASSES = tuple(a + "/" + b for a in data.MODES for b in data.MODES)
WIDTH = 32
LEVEL = Blosc(cname="zstd", clevel=1, shuffle=Blosc.SHUFFLE)


def path(split):
    check(split in VIEWS, "split")
    return OUTPUT / (split + ".jsonl.gz")


def scores(page, name):
    if name not in data.MODES or not isinstance(page, int) or not 1 <= page <= 2146:
        raise ValueError("page")
    return OUTPUT / (str(page) + "-" + name + ".scores")


def metadata(job, terminals):
    check(sha(train.REG) == job and len(terminals) == len(data.MODES), "both weights")
    settings = read(train.REG)
    raw = settings["streams"]
    check(settings == train.manifest(raw), "training course")
    for name, pin in zip(data.MODES, terminals, strict=True):
        train.document(name, pin)
    sources = (
        Path(__file__),
        *(Path(m.__file__) for m in (stream_folio, binding, point, relation, train, data)),
    )
    return dict(
        streams=raw,
        job=job,
        terminals=list(terminals),
        code={p.name: sha(p) for p in sources},
        compression=numcodecs.__version__,
        torch=str(torch.__version__),
        precision="float32/highest",
    )


def verified(pin):
    check(pin and sha(FINAL) == pin, "release")
    r = read(FINAL)
    c = r["config"]
    check(c == metadata(c["job"], c["terminals"]), "release provenance")
    for split in VIEWS:
        check(sha(path(split)) == r["ledgers"][split], "joint archive")
    return r


def single(labels):
    # All duplicate question rasters on the same page have one inference.
    # Keep every logical request in its original position.
    m = {}
    for i, item in enumerate(labels):
        m.setdefault(item["query"], i)
    return list(m.values())


def batches(labels, n):
    ix = single(labels)
    size = min(8, max(1, 32768 // n))
    for i in range(0, len(ix), size):
        yield ix[i : i + size]


def save_array(out, a):
    block = LEVEL.encode(np.ascontiguousarray(a, dtype="<f4"))
    out.write(struct.pack("<Q", len(block)))
    out.write(block)


def get_array(source, shape):
    (n,) = struct.unpack("<Q", source.read(8))
    if n <= 0 or n > np.prod(shape) * 4 + 1024:
        raise ValueError("block size")
    wire = source.read(n)
    if len(wire) != n:
        raise ValueError("short block")
    return np.frombuffer(LEVEL.decode(wire), dtype="<f4").reshape(shape)


def render(image, boxes, address, store):
    if address == -2:
        return None
    if address not in store:
        i, count = point.decode(address)
        marks = Folio(
            tuple(Glyph.from_image(image.crop(tuple(map(int, b)))) for b in boxes[i : i + count])
        )
        check(len(marks) == count, "output length")
        try:
            frames = [marks.framed()]
        except ValueError:
            frames = list(marks.pages())
        pages = []
        for payload in frames:
            digest = sha256(payload).hexdigest()
            file = OUTPUT / "pixels" / (digest + ".png")
            if not file.exists():
                with file.open("xb") as f:
                    f.write(payload)
            else:
                check(sha(file) == digest, "duplicate pixel identity")
            pages.append(digest)
        store[address] = dict(visual=marks.fingerprint, frames=pages, length=count)
    return store[address]


def solutions(logits, line, linked):
    law = relation.linked(logits, line, linked)
    ans = law.best()
    where = ans.positions
    score = law.log_prob(where)
    marginal = law.marginals()
    indices = where.masked_fill(where == -2, logits.shape[-1] - 1).unsqueeze(-1)

    def gather(x):
        return x.gather(-1, indices).squeeze(-1)

    report = torch.cat(
        (
            where.float(),
            gather(logits),
            gather(marginal),
            marginal[..., -1],
            score[..., None],
            ans.log_weight[..., None],
            law.factor[..., None],
        ),
        -1,
    )
    if not report.isfinite().all():
        raise ArithmeticError("invalid choice")
    return [
        dict(
            positions=list(map(int, v[:2])),
            logits=v[2:4],
            probabilities=v[4:6],
            absence=v[6:8],
            log_probability=v[8],
            joint=v[9],
            factor=v[10],
            stop="complete",
        )
        for v in report[0].tolist()
    ]


def camera_error(row):
    check(not row["n"] and row["file"] is None, "missing")
    return dict(
        page=row["page"],
        answers={
            k: {a: dict(stop="camera") for a in CLASSES}
            for k in sorted(set(i["query"] for i in row["queries"]))
        },
        cells={},
        scores={},
    )


@torch.inference_mode()
def produce(source, models, device, doc, tally, timing):
    stamp = perf_counter()
    leaf = source["page"]
    tally.update(pages=1, logical=len(source["queries"]), physical=len(single(source["queries"])))
    if not source["n"]:
        tally["failures"] += len(source["queries"])
        return camera_error(source)
    item, boxes = data.stored(leaf, source["file"], training=False)
    image = data.optics.original(doc[leaf - 1]).convert("RGBA")
    check(data.optics.digest(image.tobytes()) == source["photo"], "whole page")

    def gpu(x):
        return torch.as_tensor(x, device=device)[None]

    field = point.Field(gpu(item.page), gpu(item.lines))
    qs = source["queries"]
    unique = {qs[j]["query"]: j for j in single(qs)}
    for i, line in enumerate(qs):
        j = unique[line["query"]]
        check(
            item.sizes[i] == item.sizes[j] and np.array_equal(item.prompts[i], item.prompts[j]),
            "matching repeated ink",
        )
    output = {key: {} for key in unique}
    pixels = {}
    lattice = {}
    timing["loading"] += perf_counter() - stamp
    for method, model in models.items():
        current = scores(leaf, method)
        clock = perf_counter()
        eye = model.field(field)
        torch.cuda.synchronize()
        timing["encode"] += perf_counter() - clock
        with current.open("xb") as out:
            for group in batches(qs, len(boxes)):
                t = perf_counter()
                lengths = item.sizes[group]
                request = point.Request(gpu(item.prompts[group, : int(lengths.max())]), gpu(lengths))
                levels = model.read(eye, field.lines, request).logits
                torch.cuda.synchronize()
                timing["read"] += perf_counter() - t
                t = perf_counter()
                for variant in data.MODES:
                    response = solutions(levels, field.lines, variant == "grouped")
                    for j, answer in zip(group, response, strict=True):
                        output[qs[j]["query"]][method + "/" + variant] = answer
                timing["decode"] += perf_counter() - t
                t = perf_counter()
                raw = levels[0].cpu().numpy()
                check(
                    raw.shape == (len(group), 2, len(boxes) * WIDTH + 1) and raw.dtype == np.float32,
                    "dense archive",
                )
                save_array(out, raw)
                tally["scores"] += raw.size
                timing["store"] += perf_counter() - t
        t = perf_counter()
        lattice[method] = sha(current)
        tally["compressed"] += current.stat().st_size
        timing["store"] += perf_counter() - t
    stamp = perf_counter()
    for group in output.values():
        check(tuple(group) == CLASSES, "four decodes")
        for answer in group.values():
            for j in answer["positions"]:
                render(image, boxes, j, pixels)
    timing["ink"] += perf_counter() - stamp
    tally["intervals"] += len(pixels)
    return dict(page=leaf, answers=output, cells={str(k): v for k, v in pixels.items()}, scores=lattice)


def run(reg, *terminals):
    t = perf_counter()
    check(__debug__ and not OUTPUT.exists() and not FINAL.exists(), "new release only")
    blosc.set_nthreads(1)
    timing = Counter()
    config = metadata(reg, terminals)
    pages = {k: data.load(config["streams"], k)[1] for k in VIEWS}
    uncompressed = sum(
        (r["n"] * WIDTH + 1) * 16 * len(single(r["queries"]))
        for cohort in pages.values()
        for r in cohort
    )
    check(
        shutil.disk_usage(data.DIRECTORY).free > uncompressed + 40 * (1 << 30),
        "insufficient archive space",
    )
    counts, ledgers = {}, {}
    with train.stream_runtime.job(0.54) as owner, fitz.open(data.source.BOOK) as doc:
        check(owner.world == 1, "single owner")
        torch.set_float32_matmul_precision("highest")
        devices = owner.gpus
        board = train.corpus.energy(devices)
        models = {}
        for name in data.MODES:
            model = relation.Relation()
            model.load_state_dict(
                load_file(str(train.locations(name)[1] / "weights.safetensors")), strict=True
            )
            models[name] = model.to(owner.device).eval()
        (OUTPUT / "pixels").mkdir(parents=True, exist_ok=False)
        for split in VIEWS:
            counts[split] = Counter()
            answers = []
            for i, page in enumerate(pages[split], 1):
                answers.append(produce(page, models, owner.device, doc, counts[split], timing))
                if i % 20 == 0:
                    print(
                        split, i, round(perf_counter() - t, 2), counts[split]["compressed"], flush=True
                    )
            out = path(split)
            pack(out, answers)
            ledgers[split] = sha(out)
            check(data.code(list(unpack(out))) == data.code(answers), "archive")
        after = train.corpus.energy(devices)
        check(config == metadata(reg, terminals), "source pins")
        check(sum(x["logical"] for x in counts.values()) == 607 * 32, "all prompts")
        report = dict(
            config=config,
            counts=counts,
            ledgers=ledgers,
            phases=timing,
            upper_bytes=uncompressed,
            board=[board, after],
            cost=train.guard(t),
        )
        write(FINAL, report)
        print(sha(FINAL), counts, report["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
