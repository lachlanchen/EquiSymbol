"""Generate all seven response streams without opening the reference bank."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from zipfile import ZIP_STORED, ZIP_DEFLATED, ZipFile
from itertools import islice

import torch
from equisymbol import strip_author as pen
from radial.ilm.tokens import lexicon
from research.continuing_ink import emit as prev
from research.stream_camera import emit as printed
from . import preflight, learning, train, study as s
from .study import prior, c

ART = "answers/marks.zip"
ROWS = "answers/rows.jsonl.gz"
TIMES = "answers/timing.jsonl.gz"
BY_VIEW = {
    "clean": {"clean": "mixed"},
    "stream": {k: k for k in pen.CONDITIONS},
    "displaced": {"displaced": "mixed", "adapted_displaced": "adapted"},
}
STEP = 16
BUDGET = 8192


def requests(pages):
    for req in prev.feed(*pages):
        if req[0]["group"] in s.TESTS:
            yield req


def packs(cases):
    indices = sorted(cases, key=lambda i: (-len(cases[i][0]), i))
    current = []
    for i in indices:
        if current and (
            len(current) >= STEP
            or (len(current) + 1) * len(cases[current[0]][0]) > BUDGET
        ):
            yield current
            current = []
        current.append(i)
    if current:
        yield current


def run(author, desk, inputs, add, times):
    fields = []
    tasks = {m: {} for m in pen.CONDITIONS}
    for i, (q, view, source, picture, question) in enumerate(inputs):
        identity = dict(
            id=q["id"],
            ordinal=q["ordinal"],
            group=q["group"],
            trial=view,
            source=source,
        )
        record = dict(arms={})
        begin = prev.timed()
        try:
            if picture is None or question is None:
                raise ValueError("Missing photograph")
            page = desk.read(picture, question)
        except ValueError as problem:
            record["root"] = dict(stop="unavailable", message=str(problem))
            record["reader_s"] = prev.timed() - begin
            record["arms"] = {
                name: dict(stop="unavailable", seconds=0.0) for name in BY_VIEW[view]
            }
        else:
            record["reader_s"] = prev.timed() - begin
            prepared = prev.timed()
            prompt, unknown = author.book.project(page, lexicon())
            record["prepare_s"] = prev.timed() - prepared
            root = printed.packet(page.observation, add, page.question)
            root["cuts_between_views"] = sorted(page.ends)
            record.update(root=root, unknown=unknown, prompt=len(prompt))
            for name, mode in BY_VIEW[view].items():
                tasks[mode][i] = (prompt, page, name)
        fields.append(dict(**identity, **record))
    for mode, group in tasks.items():
        for ids in packs(group):
            prompts = [group[i][0] for i in ids]
            pages = [group[i][1] for i in ids]
            begin = prev.timed()
            outputs = author.answer(prompts, pages, mode)
            seconds = prev.timed() - begin
            time_id = len(times)
            times.append(
                dict(
                    mode=mode,
                    requests=[[fields[i]["ordinal"], group[i][2]] for i in ids],
                    seconds=seconds,
                    steps=max(len(out.trace) for out in outputs),
                    actions=sum(len(out.trace) for out in outputs),
                )
            )
            for i, out in zip(ids, outputs, strict=True):
                ans = (
                    printed.encoded(out.surface, add, display=True)
                    if out.surface
                    else None
                )
                fields[i]["arms"][group[i][2]] = dict(
                    answer=ans,
                    trace=out.trace,
                    stop=out.stop,
                    batch=time_id,
                    seconds=seconds / len(ids),
                )
    for field in fields:
        assert set(field["arms"]) == set(BY_VIEW[field["trial"]])
        yield field


def main(pin, control):
    start = s.start(
        "read",
        *prev.bindings(),
        *learning.deps(),
        s.R / "emit.py",
        s.path("train"),
        prior.path("read"),
        gpu=True,
    )
    assert control == s.CONTROL and c.sha(prior.path("read")) == control
    fit = s.read("train", pin)
    assert fit["verified"]
    _, book = s.curves()
    _, pages = prev.inventory(s.RESTORE, s.SCREENS)
    begin = prev.timed()
    desk, writer = preflight.native(book)
    trunk, delta, meta = pen.language("cuda:0", seed=s.SEED)
    assert fit["model"] == meta
    pen.restore(delta, s.W / train.STATE, fit["files"][train.STATE])
    assert learning.digest(delta) == fit["terminal"]
    author = pen.Author(book, trunk, delta, writer)
    startup = prev.timed() - begin
    base = prev.ledger((desk.camera, writer))
    assert base["parameters"] == 32_165_390 + 6_634_704
    resident = base["parameters"] + meta["resident"] + meta["trainable"]
    total = sum(s.GROUPS.values())
    stats = Counter()
    walls = Counter()
    seen = set()
    times = []
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        (root / "answers").mkdir()
        with ZipFile(root / ART, "x", allowZip64=True) as archive:

            def add(data, small=False):
                k = c.digest(data)
                if k not in seen:
                    archive.writestr(
                        k, data, compress_type=ZIP_DEFLATED if small else ZIP_STORED
                    )
                    seen.add(k)
                return k

            def outputs():
                begin = prev.timed()
                inputs = requests(pages)
                while part := list(islice(inputs, STEP * 3)):
                    for row in run(author, desk, part, add, times):
                        stats[row["trial"]] += 1
                        stats[row["root"]["stop"]] += 1
                        stats["answers"] += len(row["arms"])
                        walls["reader"] += row["reader_s"]
                        walls["form"] += row.get("prepare_s", 0.0)
                        yield row
                    if stats["stream"] % (STEP * 4) == 0 or stats["stream"] == total:
                        print(
                            stats["stream"],
                            total,
                            round(prev.timed() - begin, 2),
                            flush=True,
                        )
                walls["whole"] = prev.timed() - begin

            ledger = c.rows(root / ROWS, outputs())
        files = {
            ROWS: ledger,
            ART: c.sha(root / ART),
            TIMES: c.rows(root / TIMES, times),
        }
        assert stats["answers"] == 7 * total and all(stats[k] == total for k in BY_VIEW)
        for row in times:
            walls[row["mode"]] += row["seconds"]
        target = s.W / "answers"
        assert not target.exists()
        (root / "answers").rename(target)
    assert not delta.in_use
    s.finish(
        "read",
        start,
        train=pin,
        control=control,
        screens=s.SCREENS,
        restore=s.RESTORE,
        resident=resident,
        model=meta,
        native=base,
        files=files,
        alphabet=book.digest,
        stats=stats,
        seconds=walls,
        packets=len(seen),
        setup_s=startup,
        batches=len(times),
        version=torch.__version__,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
