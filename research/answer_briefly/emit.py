"""Issue all original-language requests before looking for accepted answer strings."""

from collections import Counter
import json
from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo

import torch
from equisymbol.document_eye import symbol_question, session, runtime
from equisymbol.turn_reader import Reader

from research.open_questions.emit import equivalents, parity, call, index, name as name
from research.open_questions import study as old
from equisymbol.document_eye import brief_answer
from research.reading_conversation import emit as native
from research.turn_memory import study as memory
from . import study as s, questions as q
from .study import c

FILES = (
    *native.FILES,
    *q.FILES,
    old.R / "emit.py",
    s.S / "brief_answer.py",
    memory.path("release"),
    s.path("questions"),
    s.S / "symbol_question.py",
    s.S / "conversation.py",
    s.R / "emit.py",
    "equisymbol/turn_reader.py",
    "equisymbol/page_flow.py",
    "equisymbol/language.py",
    "research/train_stream_corpus.py",
)


def issue(fd, net, ask, images, rows, b):
    calls = []
    duplicates = set()
    with ZipFile(fd, "w") as pack:
        for row in rows:
            text = row["question"]
            photo = images.read(row["photo"]) if row["photo"] else None
            digital = equivalents(net, text)
            timings = []
            for arm in row["arm_order"]:
                x = photo if arm in ("photograph", "print", "combined") else text
                record, files = call(ask[arm in ("vision", "photograph")], x, arm)
                for filename, data in files.items():
                    tag = c.digest(data)
                    assert tag == record["record"]["sha256"][filename]
                    if tag not in duplicates:
                        duplicates.add(tag)
                        pack.writestr(ZipInfo(tag), data)
                if (
                    not record["failed"]
                    and row["group"] == 0
                    and arm in ("vision", "photograph")
                ):
                    record["parity"] = parity(net, x, record)
                timings.append(record)
            calls.append(
                dict(ordinal=row["ordinal"], digital=digital, observations=timings)
            )
        body = dict(
            bindings=b,
            group=rows[0]["group"],
            calls=calls,
            owner=c.cost(c.timeline())["invocation"],
        )
        pack.writestr(ZipInfo("index.json"), json.dumps(body, allow_nan=False).encode())


def main(questions, package, release):
    now, b = s.begin("responses", *FILES, gpu=True)
    source, where = q.read(questions, reproduce=True)
    base = native.z.read("package", package)
    eye = memory.read("release", release)
    assert eye["arm"] == "motion" and eye["verified"] and eye["task"] == "english"
    assert not torch.cuda.is_initialized()
    before = s.energy.energy()
    files = {}
    owners = set()
    durations = Counter()
    roles = Counter()
    start = perf_counter()
    with session.open_reader(
        writer=True, pin=base["files"][runtime.NAME]
    ) as net, ZipFile(where) as pics:
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        camera = Reader.load(sha256=eye["reader"], device="cpu", graphs=False)
        ask = {
            True: symbol_question.Question(net, camera),
            False: brief_answer.Question(net, camera),
        }
        info = net.about
        loaded = perf_counter()
        for i in range(s.SIZE):
            key = name(i)
            path = s.W / key
            req = source[i * 3 : i * 3 + 3]
            if not path.exists():
                c.install(path, lambda fd: issue(fd, net, ask, pics, req, b))
            files[key] = c.sha(path)
            with ZipFile(path) as current:
                payload = index(current, b, req)
            owners.add(payload["owner"])
            for call_group in payload["calls"]:
                for row in call_group["observations"]:
                    durations[row["arm"]] += row["seconds"]
                    roles[
                        "unavailable" if row["failed"] else row["record"]["route"]
                    ] += 1
            if i == 0 or (i + 1) % 4 == 0:
                print(
                    "groups",
                    i + 1,
                    "seconds",
                    round(perf_counter() - loaded, 3),
                    dict(roles),
                    flush=True,
                )
        measured = s.energy.measure(before)
        assert measured["allocated"] < 23 << 30
    assert sum(roles.values()) == s.SIZE * 3 * len(s.ARMS)
    s.finish(
        "responses",
        now,
        b,
        source=questions,
        package=package,
        camera=release,
        reader=eye["reader"],
        writer=info,
        files=files,
        board_record=measured,
        startup_s=loaded - start,
        summed_s=dict(durations),
        roles=dict(roles),
        groups=s.SIZE,
        attempts=sum(roles.values()),
        owners=len(owners),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
