"""Preserve each fresh and reused answer, without a key or a transcript."""

from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import torch

from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import banded_page, ink, open_sheet
from research.reading_field import fetch, validation
from research.train_stream_corpus import energy
from research.visual_dialogue import responses
from . import study as s
from .study import c, d


def pins():
    files = [
        s.A / "protocol.md",
        s.A / "state.md",
        s.path("proof"),
        s.R / "study.py",
        s.R / "emit.py",
        "research/formal/OpenSheet.lean",
        "equisymbol/sightline_model.py",
        "equisymbol/sightline.py",
        "equisymbol/visible_reply.py",
        "research/train_stream_corpus.py",
        fetch.PATH,
        *(
            d.M / (name + ".py")
            for name in "open_sheet banded_page shared_reader sightline sightline_session surface layout intake session mixed exchange foveal print_page printed_question perception reading_field reading prompt network".split()
        ),
    ]
    return d.bind() | c.pins(files)


def originals(items):
    import pyarrow.parquet as pq

    # Restrict parquet reads to the image and identifying fields. Check the
    # question, file hash and address for *every* occurrence of a page.
    images = {}
    i = 0
    for shard in validation.shards():
        with pq.ParquetFile(shard) as table:
            for group in table.iter_batches(
                batch_size=4, columns=list(validation.FIELDS), use_threads=False
            ):
                for row in group.to_pylist():
                    x = items[i]
                    data = row["image"]["bytes"]
                    if not (
                        row["data_split"] == "val"
                        and x["id"] == str(row["questionId"])
                        and x["question"] == row["question"]
                        and c.digest(data) == x["encoded"]
                    ):
                        raise ValueError("Question or image changed")
                    if images.setdefault(x["rgb"], data) != data:
                        raise ValueError("Inconsistent repeated photograph")
                    i += 1
    assert i == len(items) and len(images) == 500
    return images


def answer(reader, source, page, mode, request):
    before = d.NOW()
    if mode == "open":
        reply = page.ask(request["question"])
    else:
        reply = reader.read(request["question"], page=source, mode=mode, document=True)
    dt = d.NOW() - before
    if not (
        reply.turn.lexical
        and reply.turn.result.request == request["question"]
        and reply.limit == 64
        and len(reply.grids) == 1
    ):
        raise ValueError("Question did not survive the public glyph path")
    details = dict(
        seconds=dt,
        grid=reply.grids[0],
        id=request["id"],
        i=request["index"],
        question=c.digest(request["question"]),
        prefix=reply.turn.result.prompt_positions,
        reused=reply.turn.result.reused,
    )
    return details, reply.answer


def write_one(reader, raw, rows, number, z, known):
    timed = {}
    page = None
    t = d.NOW()
    source = reader.inspect(raw)
    scan = d.NOW() - t
    h = rows[0]["rgb"]
    if ink.visual_hash(source.picture()) != h:
        raise ValueError("Reconstructed pixels differ from the previous photograph")
    order = s.order(number)
    with ExitStack() as stack:
        for mode in order:
            first = 0.0
            if mode == "open":
                before = d.NOW()
                page = stack.enter_context(open_sheet.open_page(reader, source))
                first = d.NOW() - before
            replies = [answer(reader, source, page, mode, x) for x in rows]
            timed[mode] = dict(open_s=first, replies=replies)
        memory = asdict(page.storage)
        checks = []
        if number < s.ISOLATE:
            checks = [
                answer(reader, source, page, "open", x) for x in (rows[-1], rows[0])
            ]
        before = d.NOW()
    closed = d.NOW() - before

    # Keep archives, comparisons and synchronisation after each measured
    # method separate from the reader's charged time.
    def record(entry):
        obs, out = entry
        return obs | dict(output=responses.archive(z, known, out) | dict(limit=64))

    before = perf_counter()
    for mode, timing in timed.items():
        timing["replies"] = [record(x) for x in timing["replies"]]
    checks = [record(x) for x in checks]
    return dict(
        index=number,
        rank=s.rank(h),
        rgb=h,
        encoded=c.digest(raw),
        n=len(rows),
        source=source.inspect(),
        memory=memory,
        order=order,
        arms=timed,
        isolation=checks,
        scan_s=scan,
        close_s=closed,
        archive_s=perf_counter() - before,
    )


def main(plan, proof):
    t = s.begin("answers", gpu=True)
    assert (plan, proof) == (s.PLAN, s.PROOF)
    binding = pins()
    if s.FRAMES.exists():
        raise FileExistsError(s.FRAMES)
    s.W.mkdir(parents=True, exist_ok=True)
    source_start = perf_counter()
    items, pages = s.requests()
    pictures = originals(items)
    data_s = perf_counter() - source_start
    counters = [energy([0])]
    with TemporaryDirectory(dir=s.W) as name:
        folder = Path(name) / "production"
        folder.mkdir()
        load = perf_counter()
        with app.opened(arm="original") as base:
            reader = banded_page.extend(base)
            assert (
                reader.about["revision"] == fetch.spec()["revision"]
                and reader.about["adapter_sha256"] is None
            )
            restore = d.NOW() - load
            counters.append(energy([0]))
            known = set()
            calls = []
            with ZipFile(folder / s.OUTPUT[1], "x") as z:
                for i, group in enumerate(pages):
                    row = write_one(
                        reader, pictures.pop(group[0]["rgb"]), group, i, z, known
                    )
                    calls.append(row)
                    if i in (0, 3, 15, s.TIMER - 1) or (i + 1) % 20 == 0:
                        print(
                            "read",
                            i + 1,
                            "questions",
                            sum(a["n"] for a in calls),
                            "wall",
                            round(c.cost(t)["wall_s"], 2),
                            "peak_MiB",
                            torch.cuda.max_memory_allocated() >> 20,
                            flush=True,
                        )
                    if i + 1 == s.TIMER:
                        counters.append(energy([0]))
            torch.cuda.synchronize()
            counters.append(energy([0]))
            meta = dict(
                reader=reader.about,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),
                max_allocated=torch.cuda.max_memory_allocated(),
                max_reserved=torch.cuda.max_memory_reserved(),
                load_s=restore,
            )
        assert not pictures
        start = perf_counter()
        c.rows(folder / s.OUTPUT[0], calls)
        ledger = perf_counter() - start
        files = {k: c.sha(folder / k) for k in s.OUTPUT}
        c.verify(binding)
        folder.rename(s.FRAMES)
    s.publish(
        "answers",
        t,
        binding,
        files=files,
        inputs=s.ORIGINAL,
        pages=len(calls),
        questions=len(items),
        timing_questions=sum(a["n"] for a in calls[: s.TIMER]),
        packets=len(known),
        model=meta,
        data_s=data_s,
        ledger_s=ledger,
        counters=counters,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
