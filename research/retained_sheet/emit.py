"""Encode one high-resolution page per condition, then fork it for each question."""

from dataclasses import asdict
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

import torch
from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import (
    banded_page,
    ink,
    retained_sheet as memory,
    site_estimator as policy,
)
from research.open_sheet import study as prior, emit as original
from research.reading_field import fetch
from research.train_stream_corpus import energy
from research.visual_dialogue import responses
from . import study as s
from .study import c, d

PART = 16


def order(i):
    j = i % len(policy.MODES)
    return policy.MODES[j:] + policy.MODES[:j]


def write_page(reader, model, raw, questions, i, z, known):
    key = questions[0]["rgb"]
    begin = d.NOW()
    source = reader.inspect(raw)
    common = d.NOW() - begin
    if ink.visual_hash(source.picture()) != key:
        raise ValueError("Changed page during optical processing")
    arms = {}
    checks = []
    for mode in order(i):
        before = d.NOW()
        with memory.open_page(reader, source, mode=mode, estimator=model) as page:
            opening = d.NOW() - before
            issued = [
                original.answer(reader, source, page, "open", x) for x in questions
            ]
            done = d.NOW()
            if mode == "response" and i < s.REPEAT:
                checks = [
                    original.answer(reader, source, page, "open", x)
                    for x in (questions[-1], questions[0])
                ]
            frame = asdict(page.storage)
            plan = page.plan
            end = d.NOW()
        close = d.NOW() - end
        arms[mode] = dict(
            open_s=opening,
            regular_s=done - before,
            close_s=close,
            details=plan,
            memory=frame,
            replies=issued,
        )
        del page

    # Archive only after generating all methods' answers. Full prediction
    # vectors remain private and are used to check selection independently.
    def persist(x):
        meta, answer = x
        return meta | dict(output=responses.archive(z, known, answer) | dict(limit=64))

    start = d.NOW()
    for meta in arms.values():
        meta["replies"] = [persist(x) for x in meta["replies"]]
        meta["details"] = meta["details"].record()
    replay = [persist(x) for x in checks]
    extra = d.NOW() - start
    return dict(
        page=i,
        source=source.inspect(),
        encoded=questions[0]["encoded"],
        n=len(questions),
        rgb=key,
        order=list(order(i)),
        scan_s=common,
        archive_s=extra,
        arms=arms,
        isolation=replay,
    )


def location(i):
    return s.REQUESTS / f"{i:04d}"


def checked(i, stamp):
    root = location(i)
    record = c.read(root / "part.json")
    if (
        record["stamp"] != stamp
        or record["first"] != i
        or set(record["files"]) != set(s.FILES)
    ):
        raise ValueError("Incompatible archive")
    for f in s.FILES:
        c.check(root / f, record["files"][f])
    return record


def part(reader, model, batch, i, stamp, images):
    with TemporaryDirectory(dir=s.REQUESTS) as tmp:
        folder = Path(tmp) / "part"
        folder.mkdir(mode=0o700)
        known = set()
        t = d.NOW()
        counters = [energy([0])]
        with ZipFile(folder / s.FILES[1], "x") as z:
            calls = [
                write_page(reader, model, images[p[0]["rgb"]], p, i + j, z, known)
                for j, p in enumerate(batch)
            ]
        c.rows(folder / s.FILES[0], calls)
        files = {f: c.sha(folder / f) for f in s.FILES}
        end = d.NOW()
        counters.append(energy([0]))
        meta = dict(
            files=files,
            pages=len(batch),
            questions=sum(map(len, batch)),
            packets=len(known),
            stamp=stamp,
            first=i,
            seconds=end - t,
            counters=counters,
            invocation=c.cost(c.timeline())["invocation"],
        )
        c.save(folder / "part.json", meta)
        folder.rename(location(i))
    return meta


def run(checks, open_recount):
    name = "answers"
    tick = s.start(name, True)
    meta, files = s.load("checks", checks)
    files |= s.code("emit") | original.pins()
    established, _ = prior.load("recount", open_recount)
    files |= c.pins([prior.path("recount")])
    assert meta["summary"]["n"] == s.CHECK and established["stage"] == "recount"
    stamp = c.digest(c.orjson.dumps(files, option=c.orjson.OPT_SORT_KEYS))
    s.REQUESTS.mkdir(parents=True, mode=0o700, exist_ok=True)
    items, pages = prior.requests()
    photos = original.originals(items)
    ready = c.cost(tick)["wall_s"]
    parts = []
    counts = [energy([0])]
    resumed = 0
    with app.opened(arm="original") as base:
        reader = banded_page.extend(base)
        assert (
            reader.about["revision"] == fetch.spec()["revision"]
            and reader.about["adapter_sha256"] is None
        )
        t = d.NOW()
        model = policy.load(s.STATE, meta["weights"], reader.net.device)
        model_s = d.NOW() - t
        startup = c.cost(tick)["wall_s"] - ready
        counts.append(energy([0]))
        for i in range(0, len(pages), PART):
            batch = pages[i : i + PART]
            if not location(i).exists():
                part(reader, model, batch, i, stamp, photos)
            else:
                resumed += 1
            rec = checked(i, stamp)
            assert rec["pages"] == len(batch) and rec["questions"] == sum(
                map(len, batch)
            )
            parts.append(rec)
            for x in batch:
                photos.pop(x[0]["rgb"])
            print(
                "pages",
                i + len(batch),
                "of",
                len(pages),
                "last",
                round(rec["seconds"], 2),
                "wall",
                round(c.cost(tick)["wall_s"], 2),
                "peak_MiB",
                torch.cuda.max_memory_allocated() >> 20,
                flush=True,
            )
            if i + len(batch) == s.TIMED:
                counts.append(energy([0]))
        assert not photos
        counts.append(energy([0]))
        hardware = dict(
            about=reader.about,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            load_s=startup,
            estimator_s=model_s,
        )
    s.publish(
        name,
        tick,
        files,
        model=hardware,
        parts=parts,
        resumed=resumed,
        checks=checks,
        estimator=meta["weights"],
        source_s=ready,
        counters=counts,
        stamp=stamp,
        prior=open_recount,
        pages=len(pages),
        questions=len(items),
        regular=len(policy.MODES) * len(items),
        primary=sum(map(len, pages[: s.TIMED])),
        total_s=sum(r["seconds"] for r in parts),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
