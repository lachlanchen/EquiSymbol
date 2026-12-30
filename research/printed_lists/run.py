"""Repeat the same bilingual requests in a resident reader and an independent application."""

from collections import defaultdict
from pathlib import Path
import json
import os
import sys
import subprocess
from time import perf_counter
from zipfile import ZipFile
import torch
from equisymbol import printed_lists as served
from equisymbol import list_page as app
from research.ink_span import study as energy
from research.list_application import run as cpu
from research.list_application.run import c, original, pictures, previous
from research.list_application.recount import what

NAME = "printed-lists"
A = c.BASE / NAME
W = c.HOME / NAME
PLAN = "445514ad3d6d7f0c3918732de5105db842d075133701b9b6db1cac2737a12a9e"
PAST = "e742a9acc5f7bf0830d2fc7e70823c275374b5d89bb5002987f2486c47ab06e3"


def isolated(group, inputs):
    root = W / group
    root.mkdir()
    for j, img in enumerate(inputs):
        (root / f"{j}.png").write_bytes(img)
    folder = root / "example"
    command = [
        Path("tools/ilm-quotes").resolve(),
        "--page",
        "0.png",
        "--read",
        "1.png",
        "--out",
        "example",
    ]
    begin = perf_counter()
    p = subprocess.run(command, cwd=root, check=True, timeout=300, capture_output=True)
    elapsed = perf_counter() - begin
    return dict(
        cli_s=elapsed, output=c.digest(p.stdout), files=c.pins(sorted(folder.iterdir()))
    ), json.loads(p.stdout)


def compare(group, stdout, resident):
    root = W / group / "example"
    record = c.read(root / "reading.json")
    files = {
        x.name: x.read_bytes() for x in root.iterdir() if x.suffix in (".png", ".eqg")
    }
    standalone = app.Lists(record, files)
    _ = cpu.inspect(standalone)
    assert c.sha(root / "index.html") == c.digest(app.view(record))
    line = {k: standalone.summary(k) for k in app.RULES}
    assert line == stdout
    return dict(
        pictures=standalone.files == resident.files,
        results=all(resident.summary(k) == line[k] for k in app.RULES),
        record={k: v for k, v in record.items() if k != "wall_s"}
        == {k: v for k, v in resident.record.items() if k != "wall_s"},
    )


def main(pin):
    assert __debug__ and pin == PAST
    t = c.start()
    os.umask(0o077)
    assert not (A / "result.json").exists()
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES") == "0" and not torch.cuda.is_initialized()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        W.stat().st_mode & 0o077 == 0
        and W.stat().st_uid == os.getuid()
        and not W.is_symlink()
    )
    old = c.read(cpu.A / "result.json", pin)
    c.verify(old["bindings"])
    ref = previous.read("read", cpu.PASS)
    src = original.read("pictures", cpu.IMAGES)
    b = c.pins(
        [
            *old["bindings"],
            *ref["bindings"],
            cpu.A / "result.json",
            c.check(A / "protocol.md", PLAN),
            "tools/ilm-quotes",
            "research/list_application/recount.py",
            "equisymbol/printed_lists.py",
            "research/printed_lists/run.py",
            "research/printed_lists/browser.py",
            "research/ink_span/study.py",
            "tests/test_printed_lists.py",
        ]
    )
    assert old["verified"] and not old["eligible_for_view"]
    selection = cpu.select(original.rows(src, pictures.INDEX))
    prior = list(
        c.consume(cpu.W / "checked.jsonl.gz", old["files"]["checked.jsonl.gz"])
    )
    frozen = {
        (x["mode"], x["ordinal"]): x
        for x in previous.rows(ref, "outputs.jsonl.gz")
        if x["mode"] in cpu.LAYOUTS and x["ordinal"] in {p[0] for p in selection}
    }
    assert len(prior) == len(frozen) == 384
    cli = {}
    exact = {}
    stdout = {}
    assert not torch.cuda.is_initialized()
    init = energy.energy()
    with ZipFile(original.file(src, pictures.PAPER)) as arch:
        for i, rank, row in selection:
            if rank:
                continue
            pair = pictures.material(arch, row, row, "clean")
            group = row["collection"]
            assert list(map(c.digest, pair)) == frozen["clean", i]["source"]
            cli[group], stdout[group] = isolated(group, pair)
        assert not torch.cuda.is_initialized() and len(cli) == 4
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        tic = perf_counter()
        net = served.load()
        torch.cuda.synchronize()
        init_s = perf_counter() - tic
        results = []
        count = defaultdict(int)
        for view in cpu.LAYOUTS:
            for i, rank, row in selection:
                group = row["collection"]
                q = frozen[view, i]
                pair = pictures.material(arch, row, row, view)
                saved = prior[len(results)]
                assert (
                    i == saved["ordinal"]
                    and view == saved["view"]
                    and q["id"] == saved["id"] == row["id"]
                )
                assert list(map(c.digest, pair)) == q["source"] == saved["inputs"]
                earlier = {k: list(map(list, v)) for k, v in cpu.expected(q).items()}
                assert earlier == saved["earlier"]
                tic = perf_counter()
                result = app.read(net, *pair)
                torch.cuda.synchronize()
                seconds = perf_counter() - tic
                reply = {k: list(map(list, v)) for k, v in cpu.inspect(result).items()}
                if not rank and view == "clean":
                    exact[group] = compare(group, stdout[group], result)
                for device, other in [("gpu", earlier), ("cpu", saved["output"])]:
                    for k, r in reply.items():
                        count["/".join((device, view, k, what(other[k], r)))] += 1
                results.append(
                    dict(
                        view=view,
                        ordinal=i,
                        id=q["id"],
                        inputs=q["source"],
                        elapsed=seconds,
                        quoted=len(result.record["items"]),
                        output=reply,
                        changed=len(reply["mode"]) != len(reply["parts"]),
                        error=None,
                        same={k: reply[k] == earlier[k] for k in reply},
                        size={k: len(reply[k]) == len(earlier[k]) for k in reply},
                    )
                )
                if len(results) % 32 == 0:
                    print(
                        view,
                        len(results),
                        sum(all(x["same"].values()) for x in results),
                        round(sum(x["elapsed"] for x in results), 2),
                        flush=True,
                    )
        meter = energy.measure(init)
        assert meter["allocated"] < 23 << 30
    assert len(results) == 384 and len(exact) == 4
    name = "delivery.jsonl.gz"
    h = c.rows(W / name, results)
    assert list(c.consume(W / name, h)) == results
    report = cpu.summary(results)
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        A / "result.json",
        dict(
            stage="result",
            bindings=b,
            cost=cost,
            board=meter,
            restore=init_s,
            files={name: h},
            observed=pin,
            read=cpu.PASS,
            counts=report,
            classification=dict(count),
            cli=cli,
            compared=exact,
            verified=True,
            eligible_for_view=cpu.supported(report),
            fresh=all(all(v.values()) for v in exact.values()),
        ),
    )
    print("result", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
