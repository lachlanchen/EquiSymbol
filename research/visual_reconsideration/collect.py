"""Generate every view once on training or assessment. No OCRBench label reads."""

import base64
from collections import Counter
from zipfile import ZipFile
from time import perf_counter
import sys

import numpy as np
import torch
from radial.stream_folio import png
from research.answer_region import writer
from equisymbol.visual_dialogue import ink, reconsider as m
from . import source, study as s
from .source import c


def compressed(examples):
    needed = {(r["file"], r["offset"]): r for r in examples}
    if len(needed) != len(examples):
        raise ValueError("Duplicate test address")
    for item, raw in source.bodies():
        key = (item["file"], item["offset"])
        if key in needed:
            r = needed.pop(key)
            if not item.items() <= r.items():
                raise ValueError("Question changed")
            yield r, raw
    if needed:
        raise ValueError("Missing publisher photograph")


def photographs(rows):
    if rows[0]["split"] in ("train", "text"):
        with ZipFile(source.IMAGE_FILE) as z:
            for row in rows:
                yield row, z.read(row["member"])
    else:
        yield from compressed(rows)


def original(row, raw):
    if c.digest(raw) != row["raw"]:
        raise ValueError("Wrong input")
    im = (
        source.photos.decode(raw, row["size"]) if "member" in row else source.image(raw)
    )
    if ink.visual_hash(im) != row["rgb"] or list(im.size) != row["size"]:
        raise ValueError("Different RGB")
    return im


def pack(data):
    return dict(sha256=c.digest(data), b64=base64.b64encode(data).decode("ascii"))


def unpack(obj):
    x = base64.b64decode(obj["b64"], validate=True)
    if c.digest(x) != obj["sha256"]:
        raise ValueError("Raw packet changed")
    return x


def field(reader, im, row, qs):
    shot, reply = reader.read(im, qs, reverse=bool(row["ordinal"] % 2))
    if tuple(reply) != (
        "first",
        *(["local", "detail"] if row["ordinal"] % 2 else ["detail", "local"]),
    ):
        raise ValueError("View order changed")
    for k in m.VIEWS:
        shot[k]["packet"] = pack(reply[k].displayed.payload)
        if not (
            np.isfinite(shot[k]["path"]).all()
            and len(shot[k]["path"]) == len(shot[k]["answer"]["boundaries"])
        ):
            raise ValueError("Invalid score trace")
    for variant in s.PREDICT:
        for a in s.policy.ACTIONS:
            if not np.isfinite(m.obs.late(shot, a, variant)).all():
                raise ValueError("Non-finite feature")
    return shot


def collect(reader, row, raw, key, policies):
    start = perf_counter()
    inputs = s.identity(row)
    im = original(row, raw)
    core = dict(input=inputs, study=key)
    try:
        qs = m.printed(row["question"])
        # Isolate failures in drawing or the visible question grid, before generation.
        m.picture(reader.reader.proc, qs)
    except ValueError as exc:
        return dict(**core, error=str(exc), preparation_s=perf_counter() - start)
    prep = perf_counter() - start
    shot = field(reader, im, row, qs)
    choices = {
        v: m.confirm(shot, m.benefit(shot, p, v), p, v) for v, p in policies.items()
    }
    return dict(
        **core,
        error=None,
        preparation_s=prep,
        print=pack(png(qs)),
        printed=ink.visual_hash(qs),
        choices=choices,
        **shot,
    )


def checked(reader, row, raw, obj):
    if obj["error"] is not None:
        return False
    im = original(row, raw)
    picture = m.printed(row["question"])
    req = m.r.request(
        reader.reader.proc,
        im,
        m.reading.take(m.prompt.drawable(row["question"]) + m.SUFFIX),
    )
    initial = m.make(
        reader.reader.proc, im, m.picture(reader.reader.proc, picture), "first"
    )
    assert initial.ids == req.ids and all(
        a.grid == b.grid and torch.equal(a.values, b.values)
        for a, b in zip(initial.planes, req.planes, strict=True)
    )
    other, _, _ = m.r.scan(reader.reader.net, req, limit=32)
    assert other.record() == obj["first"][
        "answer"
    ] and other.displayed.payload == unpack(obj["first"]["packet"])
    alt = reader.direct(im, picture, "detail").answer
    assert alt.record() == obj["detail"]["answer"] and alt.displayed.payload == unpack(
        obj["detail"]["packet"]
    )
    return True


def trial(reader, key, rows, info):
    sample = rows[:8]
    longest = max(rows, key=lambda r: len(r["question"]))
    if longest not in sample:
        sample = sample + [longest]
    t = perf_counter()
    data = []
    matches = 0
    for item, raw in photographs(sample):
        result = collect(reader, item, raw, key, {})
        if checked(reader, item, raw, result):
            matches += 1
        data.append(result)
        print("trial", len(data), matches, round(perf_counter() - t, 2), flush=True)
    assert matches >= 7
    dest = s.W / "trial.jsonl.gz"
    info.update(
        n=len(data),
        max_length=len(longest["question"]),
        parity=matches,
        elapsed_s=perf_counter() - t,
        trace=source.save_once(dest, data),
        begin=len(data) - 1,
    )
    return {"train": summary(data)}


def summary(rows):
    good = [r for r in rows if not r["error"]]
    times = ["preparation_s", "total_s", "question_s", "observe_s"]
    return dict(
        n=len(rows),
        failures=len(rows) - len(good),
        seconds={k: sum(x[k] for x in good) for k in times},
        reading_s={k: sum(r[k]["reading_s"] for r in good) for k in m.VIEWS},
        changed={k: sum(not m.obs.same(r, k) for r in good) for k in s.policy.ACTIONS},
        complete={k: sum(r[k]["answer"]["valid"] for r in good) for k in m.VIEWS},
        actions={
            v: dict(
                Counter(x["choices"][v]["action"] for x in good if v in x["choices"])
            )
            for v in s.PREDICT
        },
    )


def batches(reader, stage, key, rows, policies, t):
    blocks = []
    label = rows[0]["split"]
    stream = iter(photographs(rows))
    complete = 0
    for i in s.numblocks(len(rows)):
        batch = rows[i : i + s.BLOCK]
        dest = s.part(stage, label, i)
        past = dest.exists()
        items = [next(stream) for _ in batch]
        if [pair[0] for pair in items] != batch:
            raise ValueError("Image order mismatch")
        if past:
            digest = c.sha(dest)
            data = list(c.consume(dest, digest))
            if [x["input"] for x in data] != list(map(s.identity, batch)) or any(
                x["study"] != key for x in data
            ):
                raise ValueError("Incompatible interrupted batch")
        else:
            data = [collect(reader, item, raw, key, policies) for item, raw in items]
            digest = c.rows(dest, data)
        complete += sum(r["error"] is None for r in data)
        blocks.append(dict(first=i, file=digest, resumed=past))
        print(
            stage,
            label,
            i + len(batch),
            len(rows),
            complete,
            round(perf_counter() - t, 2),
            flush=True,
        )
    if next(stream, None) is not None:
        raise ValueError("Unwritten questions")
    return blocks


def main(stage, pop, prior, method, proof):
    t = s.start(stage, True)
    if (method, proof) != (s.METHOD, s.PROOF) or stage not in (
        "trial",
        "learn",
        "read",
    ):
        raise ValueError("Release order")
    extra = []
    policies = {}
    if stage == "read":
        fit = s.read("fit", prior)
        if fit["population"] != pop:
            raise ValueError("Different examples")
        extra += s.files(fit) + [s.path("fit")]
        policies = s.models(fit)
        tags = s.HELD
    else:
        if stage == "learn":
            if s.read("trial", prior)["population"] != pop:
                raise ValueError("Different training cohort")
            extra.append(s.path("trial"))
        elif prior != s.INK:
            raise ValueError("Wrong model")
        tags = ("train",)
    population, b = s.binding(pop, s.R / "collect.py", *extra)
    inputs = {k: source.load(k, population) for k in tags}
    key = s.code(dict(bindings=b, stage=stage, prior=prior))
    gpu, info, parts = {}, {}, {}
    print("begin", stage, key, flush=True)
    with writer.opened(gpu, s.INK) as base:
        reader = m.Reader.restore(base)
        info.update(
            address=reader.eye.pin,
            matcher=reader.finder.pins,
            components=reader.finder.components,
            reader=reader.eye.count,
        )
        if stage == "trial":
            counts = trial(reader, key, inputs["train"], info)
        else:
            start = perf_counter()
            for tag in tags:
                parts[tag] = batches(reader, stage, key, inputs[tag], policies, start)
            info.update(elapsed_s=perf_counter() - start)
        del reader
    if stage != "trial":
        counts = {}
        for tag in tags:
            replay = s.records(stage, tag, dict(parts=parts, run=key), inputs[tag])
            counts[tag] = summary(list(replay))
    s.save(
        t,
        stage,
        b,
        population=pop,
        prior=prior,
        run=key,
        parts=parts,
        gpu=gpu,
        collection=info,
        counts=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
