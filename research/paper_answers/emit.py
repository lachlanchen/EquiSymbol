"""Use the existing passage writer on the frozen selection of page regions."""

from collections import Counter
import json
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import torch
from research.article_answers import emit as common
from . import input as p, study as s
from .study import c


def emit(fd, writer, source, row, pins):
    calls = []
    seen = set()
    with ZipFile(fd, "w", allowZip64=True) as archive:
        for task in row["calls"]:
            answers = []
            for name in task["order"]:
                entry = task["arms"][name]
                if not task["source"] or not entry["fields"]:
                    start = perf_counter()
                    value = dict(failure="no field", skipped=True)
                    value["seconds"] = perf_counter() - start
                else:
                    value, files = common.run(task, entry, writer, source)
                    for key, data in files.items():
                        h = c.digest(data)
                        assert h == value["record"]["sha256"][key]
                        if h not in seen:
                            archive.writestr(ZipInfo(h), data)
                            seen.add(h)
                answers.append(dict(arm=name, **value))
            calls.append(dict(key=task["key"], serial=task["serial"], results=answers))
        info = dict(
            paper=row["paper"],
            ordinal=row["ordinal"],
            bindings=pins,
            calls=calls,
            owner=c.cost(c.timeline())["invocation"],
        )
        archive.writestr(
            ZipInfo("calls.json"), json.dumps(info, allow_nan=False).encode()
        )


def name(i):
    assert 0 <= i < 88
    return f"answers/paper-{i:02d}.zip"


def main(source, package):
    assert package == s.PACKAGE
    t, b = s.begin(
        "read",
        *common.FILES,
        s.path("sources"),
        "research/article_answers/emit.py",
        gpu=True,
    )
    spec = common.native.z.read("package", package)
    data, path = p.inputs(source)
    parent = s.W / "answers"
    parent.mkdir(mode=0o700, exist_ok=True)
    assert (
        parent.is_dir()
        and not parent.is_symlink()
        and not parent.stat().st_mode & 0o077
    )
    pins = dict(b, source=source, writer=package)
    board = s.energy.energy()
    counts = Counter()
    times = Counter()
    files = {}
    owners = set()
    begin = perf_counter()
    with common.session.open_reader(
        writer=True, pin=spec["files"][common.runtime.NAME]
    ) as net, ZipFile(path) as pages:
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        model = net.about
        writer = common.excerpts.Writer(net)
        view = p.Pages(pages)
        loaded = perf_counter()
        for i, row in enumerate(data):
            key = name(i)
            dst = s.W / key
            if not dst.exists():
                c.install(dst, lambda fd: emit(fd, writer, view, row, pins))
            files[key] = c.sha(dst)
            with ZipFile(dst) as z:
                doc = common.index(z, pins, row)
            owners.add(doc["owner"])
            for q in doc["calls"]:
                for v in q["results"]:
                    kind = (
                        "absent"
                        if v.get("skipped")
                        else "failed"
                        if "failure" in v
                        else v["record"]["route"]
                    )
                    counts[kind] += 1
                    if kind != "absent":
                        times[v["arm"]] += v["seconds"]
            if (i + 1) % 4 == 0:
                print(
                    i + 1, counts.total(), round(perf_counter() - loaded, 2), flush=True
                )
        meter = s.energy.measure(board)
        assert meter["allocated"] < 23 << 30
    assert counts.total() == 4 * s.TOTAL
    assert sum(f.stat().st_size for f in s.W.rglob("*") if f.is_file()) < 4 << 30
    s.finish(
        "read",
        t,
        b,
        source=source,
        package=package,
        model=model,
        board_record=meter,
        seconds=perf_counter() - begin,
        restore_s=loaded - begin,
        files=files,
        calls=dict(times),
        paths=dict(counts),
        owners=len(owners),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
