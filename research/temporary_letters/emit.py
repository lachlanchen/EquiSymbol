"""Query only images and the two requests, each with its own independent history."""

from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
from statistics import median
import sys
from zipfile import ZipFile

import cv2
import torch
from equisymbol import sightline
from equisymbol.visual_dialogue import (
    letter_reader as layer,
    temporary_letters as m,
    prompt,
)
from research.ink_in_context import produce as inputs
from research.follow_ink import machine
from .study import (
    c,
    N,
    W,
    FILES,
    EDIT,
    TYPES,
    ARMS,
    start,
    publish,
    locked,
    images,
    timings,
)


def prepare(owner, text, channel):
    obj = owner.inspect(text)
    if channel == "typed" and obj.lexical(owner.proc.tokenizer) != text:
        return None
    if channel == "picture" and not m.ink.supported(prompt.drawable(text)):
        return None
    q = layer.Question.make(owner, obj, channel == "picture")
    if q.line is None and channel != "picture":
        raise ArithmeticError("Question path changed")
    return q


def run(reader, image, z, questions, store):
    t0 = machine.now()
    page = reader.find(image)
    t1 = machine.now()
    result = dict(
        mode=z,
        size=image.size,
        boxes=[x.box for x in page.sites],
        tags=page.boxes,
        cut_s=t1 - t0,
    )
    if z == "plain":
        return result
    keys = [(name, i) for name in TYPES for i in range(2)]
    active = []
    query = {}
    for name, i in keys:
        q = prepare(reader.owner, questions[i], name)
        if q:
            active.append(q)
        query[name + str(i)] = q
    t2 = machine.now()
    replies = iter(reader.observe(page, active, "all") if active else [])
    t3 = machine.now()
    output = {}
    for key, q in query.items():
        if q is None:
            output[key] = None
            continue
        entry = next(replies)
        result_by_arm = {}
        for arm in ARMS:
            r, files = entry.export(arm, summary=True)
            for name, v in files.items():
                h = inputs.store(store, v, name.split(".")[-1])
                if r["files"][name] != h:
                    raise ArithmeticError("Output error")
            result_by_arm[arm] = r["output"]
        if (
            len(page.sites) <= 2
            and result_by_arm["all"]["ties"] != result_by_arm["cycle"]["ties"]
        ):
            raise ArithmeticError("Two-site ranking")
        output[key] = dict(
            asked=q.material.glyphs.fingerprint,
            prompt=c.digest(m.png(q.material.picture()))
            if q.view is not None
            else c.digest(q.line),
            observations=entry.observations,
            return_by_arm=result_by_arm,
            residual=m.residual(entry.scores),
        )
    end = machine.now()
    result.update(queries=output, prep_s=t2 - t1, read_s=t3 - t2, return_s=end - t3)
    return result


def main_rows(rows, db, reader, archive, totals):
    for i, row in enumerate(rows):
        enc = {}
        for z in ("plain", *EDIT):
            image = inputs.fetch(row, z, db)
            data = enc[z] = run(reader, image, z, row["asks"], archive)
            for key in ("cut_s", "read_s", "return_s", "prep_s"):
                totals[key] += data.get(key, 0)
            if z == "plain":
                totals["plain_proposals"] += len(data["boxes"])
                continue
            totals["renamed_pages"] += len(data["boxes"])
            for q in data["queries"].values():
                if q is None:
                    totals["unrendered"] += 1
                else:
                    totals["requests"] += 1
                    totals["suffixes"] += len(q["observations"])
                    totals["abstentions"] += int(not data["boxes"])
                    totals["returns"] += len(ARMS)
        yield dict(i=i, inputs=row["views"], images=enc)
        if (i + 1) % 32 == 0:
            print(
                "prints",
                i + 1,
                N,
                "questions",
                totals["requests"],
                "read_s",
                round(totals["read_s"], 2),
                flush=True,
            )


def time_rows(rows, db, reader, archive, groups):
    selected = [(i, r) for i, r in enumerate(rows) if r["source"] == "four"][:32]
    for rank, (i, row) in enumerate(selected):
        image = inputs.fetch(row, EDIT[0], db)
        for kind in TYPES:
            for method in timings(rank):
                start = machine.now()
                page = reader.find(image)
                question = prepare(reader.owner, row["asks"][0], kind)
                cut = machine.now()
                if not question:
                    yield dict(i=i, channel=kind, method=method, unrendered=True)
                    continue
                e = reader.observe(page, [question], method)[0]
                scored = machine.now()
                meta, files = e.export(method, summary=True)
                end = machine.now()
                for name, b in files.items():
                    inputs.store(archive, b, name.split(".")[-1])
                groups[kind + "_" + method].append(end - start)
                yield dict(
                    i=i,
                    channel=kind,
                    method=method,
                    unrendered=False,
                    result=meta,
                    prepare_s=cut - start,
                    score_s=scored - cut,
                    write_s=end - scored,
                    total_s=end - start,
                )


@torch.inference_mode()
def main(plan_pin):
    t, b = start("emit", gpu=True)
    if b["evidence/stream-v1/temporary-letters/protocol.md"] != plan_pin:
        raise ValueError("Plan")
    cv2.setNumThreads(1)
    rows = inputs.inputs(locked()["sources"])
    if len(rows) != N or any((W / name).exists() for name in FILES):
        raise ValueError("Source count or prior release")
    totals = Counter()
    groups = defaultdict(list)
    with images() as db, TemporaryDirectory(dir=W) as name:
        from pathlib import Path

        d = Path(name)
        before = machine.sample(0)
        init = c.timeline()[0]
        with sightline.opened("0") as owner:
            reader = layer.Reader(owner)
            tick = machine.now()
            loaded = machine.sample(0)
            with ZipFile(d / FILES[1], "x") as archive:
                c.rows(d / FILES[0], main_rows(rows, db, reader, archive, totals))
                middle = machine.sample(0)
                c.rows(d / FILES[2], time_rows(rows, db, reader, archive, groups))
            end = machine.now()
            last = machine.sample(0)
            usage = dict(
                load_s=tick - init,
                session_s=end - tick,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                samples=[before, loaded, middle, last],
                board_j=machine.consumed(before, last),
                reading_j=machine.consumed(loaded, middle),
            )
            if usage["peak_allocated"] > 22 << 30:
                raise RuntimeError("Peak")
            counts = dict(
                owner.about["components"],
                drawing_detector=sum(p.numel() for p in reader.detector.parameters()),
            )
            about = dict(
                owner.about, components=counts, parameters=sum(counts.values())
            )
        if totals["requests"] + totals["unrendered"] != 8 * N:
            raise ValueError("Missing calls")
        for filename in FILES:
            (d / filename).rename(W / filename)
    timings_by_group = {
        k: dict(median_s=median(v), n=len(v), seconds=sum(v)) for k, v in groups.items()
    }
    publish(
        "emit",
        t,
        b,
        model=about,
        source=locked()["sources"],
        letters=reader.labels,
        prints=N,
        counts=dict(totals),
        costs=usage,
        timings=timings_by_group,
        files={f: c.sha(W / f) for f in FILES},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
