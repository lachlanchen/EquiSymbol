"""Run the same local writer on each visual selection without loading answers."""

from collections import Counter
import json
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import torch
from equisymbol.document_eye import excerpts, runtime, session, conversation
from research.reading_conversation import emit as native
from . import study as s, sources as p
from .study import c

FILES = (
    *p.FILES,
    *native.FILES,
    s.R / "emit.py",
    s.S / "conversation.py",
    s.S / "symbol_question.py",
    s.S / "pages.py",
    "equisymbol/visual_dialogue/reading_field.py",
    "equisymbol/visual_dialogue/sightline_session.py",
    "equisymbol/visual_dialogue/prompt.py",
    s.path("sources"),
)


def stage(k):
    if k not in range(s.CHUNKS):
        raise ValueError(k)
    return "part-" + str(k)


def run(task, entry, writer, view):
    q = view(task["source"])
    sources = [view(x["source"]) for x in entry["fields"]]
    t = perf_counter()
    try:
        out = writer.ask(sources, q, symbols=entry["symbols"])
    except ValueError as err:
        torch.cuda.synchronize()
        return dict(failure=str(err), seconds=perf_counter() - t), {}
    torch.cuda.synchronize()
    return dict(record=out.record, seconds=perf_counter() - t), out.files


def issue(fd, writer, view, record, pins):
    calls = []
    emitted = set()
    with ZipFile(fd, "w", allowZip64=True) as dest:
        for task in record["calls"]:
            results = []
            for arm in task["order"]:
                report, blobs = run(task, task["arms"][arm], writer, view)
                for name, blob in blobs.items():
                    k = c.digest(blob)
                    assert k == report["record"]["sha256"][name]
                    if k not in emitted:
                        dest.writestr(ZipInfo(k), blob)
                        emitted.add(k)
                results.append(dict(arm=arm, **report))
            calls.append(dict(key=task["key"], serial=task["serial"], results=results))
        meta = dict(
            bindings=pins,
            paper=record["paper"],
            ordinal=record["ordinal"],
            calls=calls,
            owner=c.cost(c.timeline())["invocation"],
        )
        dest.writestr(ZipInfo("calls.json"), json.dumps(meta, allow_nan=False).encode())


def index(z, pins, record):
    r = json.loads(z.read("calls.json"))
    assert (r["paper"], r["ordinal"], r["bindings"]) == (
        record["paper"],
        record["ordinal"],
        pins,
    )
    saved = {"calls.json"}
    for c1, c2 in zip(r["calls"], record["calls"], strict=True):
        assert (c1["key"], c1["serial"]) == (c2["key"], c2["serial"])
        assert [x["arm"] for x in c1["results"]] == c2["order"]
        for result in c1["results"]:
            assert 0 < result["seconds"] < 14400
            if "failure" not in result:
                files = result["record"]["sha256"]
                assert set(files) == set(conversation.CORE)
                saved.update(files.values())
            else:
                assert "record" not in result
    assert sorted(saved) == sorted(z.namelist())
    return r


def main(k, source, package, *previous):
    k = int(k)
    assert k == len(previous)
    t, b = s.begin(stage(k), *FILES, gpu=True)
    spec = native.z.read("package", package)
    records, archive = p.source(source)
    for j, h in enumerate(previous):
        doc = s.read(stage(j), h)
        assert doc["verified"] and doc["source"] == source and doc["package"] == package
    home = s.W / "calls"
    home.mkdir(mode=0o700, exist_ok=True)
    assert not home.is_symlink() and not home.stat().st_mode & 0o077
    pins = dict(b, **{"writer": package, "source": source})
    assert not torch.cuda.is_initialized()
    board = s.energy.energy()
    start = perf_counter()
    files = {}
    owners = set()
    results = Counter()
    times = Counter()
    resumed = 0
    with session.open_reader(
        writer=True, pin=spec["files"][runtime.NAME]
    ) as net, ZipFile(archive) as bank:
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        model = net.about
        writer = excerpts.Writer(net)
        input_view = p.Gallery(bank)
        loaded = perf_counter()
        for i in p.interval(k):
            name = p.name(i)
            path = s.W / name
            row = records[i]
            if path.exists():
                resumed += 1
            else:
                c.install(path, lambda fd: issue(fd, writer, input_view, row, pins))
            files[name] = c.sha(path)
            with ZipFile(path) as z:
                data = index(z, pins, row)
            owners.add(data["owner"])
            for query in data["calls"]:
                for x in query["results"]:
                    role = "unavailable" if "failure" in x else x["record"]["route"]
                    times[x["arm"]] += x["seconds"]
                    results[role] += 1
            if i % 4 == 0 or i + 1 == p.interval(k).stop:
                print(
                    k, i, dict(results), round(perf_counter() - loaded, 1), flush=True
                )
        measured = s.energy.measure(board)
        assert measured["allocated"] < 23 << 30
    attempts = sum(len(records[i]["calls"]) for i in p.interval(k)) * len(s.ARMS)
    assert sum(results.values()) == attempts
    size = sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file())
    assert size < 10 << 30
    s.finish(
        stage(k),
        t,
        b,
        source=source,
        package=package,
        model=model,
        previous=previous,
        verified=True,
        files=files,
        board_record=measured,
        startup_s=loaded - start,
        seconds=perf_counter() - start,
        owners=len(owners),
        resumed=resumed,
        attempts=attempts,
        paths=dict(results),
        calls=dict(times),
        study_bytes=size,
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
