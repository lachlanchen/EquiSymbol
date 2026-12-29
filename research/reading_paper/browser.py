"""Replay photo and glyph inputs by loopback and inspect the reader in a browser."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import json
import os
import sys

import numpy as np
from playwright.sync_api import sync_playwright
from radial.ilm.tokens import vocabulary

import ilm_client
from equisymbol.document_eye import shape_reply, runtime
from equisymbol.visual_dialogue import reading, print_run
from research.reading_conversation import browser as ui, notes
from . import study as s, write, seal
from .study import c


PLAN = "ce84d4aa55a61b72bf18d65a1551c8f3ef5216421667a44c82c60a637d10dcec"
FOLDER = Path("equisymbol/document_eye")
NOTICE = "市图书馆周一闭馆。周二至周五，阅览室上午九点开放，下午六点关闭。周六和周日，阅览室上午十点开放，下午四点关闭。"
ASK = "阅览室周末下午几点关闭？"


def examine(reply):
    r = reply.record
    report = r["trace"]
    assert r["mode"] == "compose" and r["task"] == "compose"
    assert (
        r["model"]["writing_audit"]
        == "6e37fefa773086e5416326082328aecba489afe3fd93d8468bf0adb30c838be0"
    )
    payload = {}
    for name in ("source", "question", "answer"):
        obj = payload[name] = reading.opaque(reply.files[name + ".eqg"])
        boundaries = (
            [step["rect"] for step in report[:-1]]
            if name == "answer"
            else r["fields"][name]["boxes"]
        )
        picture = reply.files[name + ".png"]
        runtime.verify(reply.files[name + ".eqg"], picture, boundaries, obj)
        assert print_run.recover(s.image(picture), boundaries) == obj
    assert len(payload["answer"]) == r["length"] and report[-1]["kind"] == reply.stop
    for mark, step in zip(payload["answer"].cells, report[:-1], strict=True):
        assert (
            mark.digest == step["image"]
            and 0 < step["component"] <= step["mass"] + 1e-5
        )
        if step["op"] == "draw":
            continue
        f = step["field"]
        assert payload[f].cells[step["index"]] == mark
        assert r["fields"][f]["boxes"][step["index"]] == step["box"]
    return payload


def archived(api, release):
    locked = s.read("seal", release["seal"])
    record = s.read("write", locked["write"])
    opt = s.read("optical", record["optical"])
    calls = {
        (r["scene"], r["key"]["panel"], r["key"]["i"]): r
        for r in c.consume(s.W / write.CALLS, record["files"][write.CALLS])
    }
    assert len(calls) == 384
    log = []
    with ZipFile(s.file(record, write.FILES)) as answers:
        for view, strips, images in write.cases(opt):
            key = view["key"]
            for method, (p, q) in (("anonymous", strips), ("registered", images)):
                sample = calls[method, key["panel"], key["i"]]
                folder = sample["folder"]
                raw = answers.read(folder + "reading.json")
                assert c.digest(raw) == sample["report"]
                prior = json.loads(raw)
                now = perf_counter()
                info = dict(
                    panel=key["panel"],
                    i=key["i"],
                    scene=method,
                    original=sample["report"],
                )
                try:
                    reply = api.ask(q, p, mode="compose")
                except ilm_client.ReadingError as exc:
                    info.update(failed=c.digest(str(exc)), same=False)
                else:
                    wall = perf_counter() - now
                    got = examine(reply)
                    actual = reply.record
                    assert record["model"] == actual["model"]
                    same = {}
                    for field in ("answer", "source", "question"):
                        blob = answers.read(folder + field + ".eqg")
                        assert c.digest(blob) == prior["hashes"][field + ".eqg"]
                        assert (reading.opaque(blob) == got[field]) or field == "answer"
                        same[field] = reading.opaque(blob) == got[field]
                        for ext in (".eqg", ".png"):
                            name = field + ext
                            same[name] = prior["hashes"][name] == c.digest(
                                reply.files[name]
                            )
                    same["stop"] = actual["stop"] == prior["stop"]
                    same["origin"] = [
                        (t.get("op"), t.get("field"), t.get("index"))
                        for t in prior["trace"]
                    ] == [
                        (t.get("op"), t.get("field"), t.get("index"))
                        for t in actual["trace"]
                    ]
                    info.update(
                        same=all(same[k] for k in ("answer", "stop", "answer.png")),
                        match=same,
                        hashes=actual["sha256"],
                        n=actual["length"],
                        stop=actual["stop"],
                        service_seconds=reply.seconds,
                        wall=wall,
                    )
                log.append(info)
                if len(log) % 32 == 0:
                    print(
                        len(log),
                        round(sum(k.get("wall", 0) for k in log), 1),
                        flush=True,
                    )
    assert len(log) == 256
    summary = {}
    for panel in s.o.PANELS:
        for name in ("anonymous", "registered"):
            a = [r for r in log if r["panel"] == panel and r["scene"] == name]
            assert len(a) == 64
            ms = [1000 * r["wall"] for r in a if "wall" in r]
            summary[panel + "/" + name] = dict(
                n=len(a),
                identical=sum(x["same"] for x in a),
                failures=sum("failed" in x for x in a),
                counts=Counter(
                    k for v in a for k, v0 in v.get("match", {}).items() if v0
                ),
                seconds=sum(ms) / 1000,
                median_ms=float(np.median(ms)) if ms else None,
                p95_ms=float(np.percentile(ms, 95)) if ms else None,
                marks=sum(x.get("n", 0) for x in a),
                stopped=Counter(x.get("stop", "failed") for x in a),
            )
    return log, summary


def inspect(tab, reply, folder):
    item = tab.locator("#thread article").last
    files = {}
    deck = item.locator(".shape-deck")
    n = reply.record["length"]
    labels = []
    if n:
        deck.wait_for()
        for index in (1, n):
            deck.locator("input").evaluate(
                "(e,i)=>{e.value=i;e.dispatchEvent(new Event('input'))}", index
            )
            read = deck.locator("strong").inner_text()
            assert read.startswith(str(index) + " / " + str(n) + " ")
            kind = reply.record["trace"][index - 1]["op"]
            options = {
                "draw": ("Drawn", "从字形库"),
                "continue": ("Follow", "沿原文"),
                "jump": ("Copy", "从所选"),
            }
            assert any(phrase in read for phrase in options[kind]), read
            labels.append(read)
            deck.scroll_into_view_if_needed()
            ui.capture(tab, folder / ("last.png" if len(labels) > 1 else "first.png"))
    else:
        assert not deck.count()
        ui.capture(tab, folder / "empty.png")
    for name in ("answer.eqg", "answer.png"):
        with tab.expect_download() as wait:
            item.locator(f'a[download="{name}"]').click()
        data = wait.value
        assert data.suggested_filename == name
        data.save_as(folder / name)
        assert (folder / name).read_bytes() == reply.files[name]
    assert reading.opaque((folder / "answer.eqg").read_bytes()) == reading.opaque(
        reply.glyphs
    )
    for path in folder.iterdir():
        files[path.name] = c.sha(path)
    return labels, files


def example(api, tab, change, folder):
    body = NOTICE.replace("下午四点", "下午三点") if change else NOTICE
    front = notes.edit(tab, body, ASK, change)
    seen, files = inspect(tab, front, folder)
    token = vocabulary()
    tests = [
        ("pasted", front),
        ("typed", api.ask(ASK, body, mode="compose")),
        (
            "ids",
            api.ask(list(token.encode(ASK)), list(token.encode(body)), mode="compose"),
        ),
        (
            "glyphs",
            api.ask(
                front.files["question.eqg"], front.files["source.eqg"], mode="compose"
            ),
        ),
        (
            "picture",
            api.ask(
                front.files["question.png"], front.files["source.png"], mode="compose"
            ),
        ),
    ]
    samples = {}
    base = examine(front)
    for name, reply in tests:
        cells = examine(reply)
        same = all(
            tuple(map(seal.key, base[k].cells)) == tuple(map(seal.key, cells[k].cells))
            for k in base
        )
        samples[name] = dict(
            stop=reply.stop,
            shapes=same,
            equal=front.glyphs == reply.glyphs,
            length=len(cells["answer"]),
            forms=[f["form"] for f in reply.record["fields"].values()],
            seconds=reply.seconds,
            hashes=reply.record["sha256"],
        )
        if name in ("typed", "ids", "glyphs"):
            assert same and front.glyphs == reply.glyphs and reply.stop == front.stop
        with TemporaryDirectory() as storage:
            path = Path(storage) / "reading"
            reply.save(path)
            for filename, blob in reply.files.items():
                assert (path / filename).read_bytes() == blob
            assert json.loads((path / "record.json").read_text()) == reply.record
    # Reuse the emitted strip as direct question input.
    if front.glyphs and len(base["answer"]):
        next_reply = api.ask(front.glyphs, body, mode="compose")
        assert examine(next_reply)["question"] == base["answer"]
    return dict(
        request=c.digest(body),
        prompt=c.digest(ASK),
        endpoints=seen,
        samples=samples,
        files=files,
        tally=Counter(x["op"] for x in front.record["trace"][:-1]),
    )


def boundaries(api):
    out = {}
    for p, q, ok in [(381, 128, True), (382, 128, False), (380, 129, False)]:
        try:
            reply = api.ask("谁" * q, "日" * p, mode="compose")
        except ilm_client.ReadingError:
            assert not ok
            out[f"{p}+{q}"] = "refused"
        else:
            assert ok
            result = examine(reply)
            assert len(result["source"]) == p and len(result["question"]) == q
            out[f"{p}+{q}"] = "read"
    return out


def preview(api, work):
    issues = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            tab = browser.new_page(
                viewport=dict(width=1380, height=940),
                locale="en-US",
                accept_downloads=True,
            )
            tab.on("pageerror", lambda e: issues.append(str(e)))
            tab.on(
                "request",
                lambda r: None
                if r.url.startswith((ui.ROOT, "blob:", "data:"))
                else issues.append("external"),
            )
            assert tab.goto(ui.ROOT).ok
            tab.locator("#send:enabled").wait_for()
            tab.locator("#action").select_option("compose")
            results = {}
            for name in ("initial", "changed"):
                folder = work / name
                folder.mkdir()
                results[name] = example(api, tab, name == "changed", folder)
            assert not issues, issues
            tab.close()
            return results
        finally:
            browser.close()


def server(pid, cpu):
    assert str(int(pid)) == pid and int(pid) > 1
    proc = Path("/proc") / pid
    here = Path.cwd().resolve()
    assert (proc / "cwd").resolve() == here
    cmd = (proc / "cmdline").read_bytes().split(b"\0")
    assert b"--compose" in cmd and (b"--cpu" in cmd) == cpu
    pins = {os.readlink(d) for d in (proc / "fd").iterdir() if d.is_symlink()}
    has_gpu = any(d.startswith("/dev/nvidia") for d in pins)
    record = dict(gpu=has_gpu)
    if cpu:
        assert not has_gpu and len(os.sched_getaffinity(int(pid))) == 1
        root = Path("/sys/fs/cgroup") / (proc / "cgroup").read_text().split("::")[
            -1
        ].strip().lstrip("/")
        for tag in ("memory.max", "memory.swap.max", "memory.peak", "memory.swap.peak"):
            record[tag] = (root / tag).read_text().strip()
        assert int(record["memory.max"]) <= 7 << 30 and record["memory.swap.max"] == "0"
    return record


def run(pid, role):
    assert role in ("cpu", "hybrid")
    cpu = role == "cpu"
    t, b = s.start(
        role,
        s.path("result"),
        c.check(s.A / "application.md", PLAN),
        s.R / "browser.py",
        s.R / "seal.py",
        s.R / "write.py",
        s.R / "optical.py",
        FOLDER / "shape_reply.py",
        FOLDER / "room.py",
        FOLDER / "room.css",
        FOLDER / "room.js",
        FOLDER / "runtime.py",
        "research/reading_conversation/notes.py",
        "research/reading_conversation/browser.py",
        "ilm_client.py",
        "tools/ilm",
        "docs/leaf.md",
    )
    assert int(c.cost(t)["memory.max"]) <= 7 << 30
    result = s.read("result", shape_reply.PAPER)
    api = ilm_client.Reader()
    features = api.capabilities()
    assert features["compose"] and bool(features["about"]["writer"]) != cpu
    before = server(pid, cpu)
    files = {}
    replay = {}
    if cpu:
        rows, replay = archived(api, result)
        files["cpu.jsonl.gz"] = c.rows(s.W / "cpu.jsonl.gz", rows)
        print(replay, flush=True)
    bounds = boundaries(api)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        examples = preview(api, work)
        for name in examples:
            for f in (work / name).iterdir():
                dst = s.A / (role + "-samples") / name / f.name
                if dst.exists():
                    c.check(dst, c.sha(f))
                else:
                    c.install(dst, lambda fd: fd.write(f.read_bytes()))
    passed = cpu and all(x["identical"] >= 0.95 * x["n"] for x in replay.values())
    s.publish(
        role,
        t,
        b,
        result=shape_reply.PAPER,
        files=files,
        counts=replay,
        before=before,
        after=server(pid, cpu),
        passes=passed if cpu else None,
        companion=not cpu,
        bounds=bounds,
        examples=examples,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
