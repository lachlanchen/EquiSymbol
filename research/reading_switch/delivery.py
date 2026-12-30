"""Rerun original public examples by way of the installed-format command, in fresh processes."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from PIL import Image

from equisymbol import reading_switch as app
from equisymbol.ask_page import overlay
from equisymbol.sign_register import pack
from radial.ilm.tokens import vocabulary
from . import study as s
from .grade import normal
from .study import c

RULE = "16c02f3cb15b9b754c59159024f8ebfe7383acfa66ffa25947542b3478b7da59"
SOURCES = c.BASE / "document-desk/sources"
REQUESTS = SOURCES / "requests.json"
PRINT = c.BASE / "one-model/examples/print.png"
CLI = Path("tools/ilm-ask")
APPLICATION = s.BASE / "examples"
BIND = {
    SOURCES
    / "article.png": "9ce4e62bd77b66ab3d7d390676aeb09131c34eaddf6a578a332712ba4c4f130b",
    SOURCES
    / "notice.png": "8909f0a6a8567998ae0b0d7a4ca748cfed0783a2090d7f754ac31f6ebbaf76c7",
    SOURCES
    / "edit.png": "ff66f3d89c56dcc00c7d93f44dc82dad2f2b1848b05b90a10d097c204bf2b4ba",
    REQUESTS: "1d378729c2d32dd18f2079dbe1673ea15157c287e19520d68fba52b14c3559aa",
    PRINT: "a62791db0ef8265920436c4b89db22b1de5cc1ac56324057967d98dc6caf0993",
    s.BASE / "application.md": RULE,
}
PAGE = "The baker wore a red coat."
ASK = "Who wore a coat?"
TYPES = ("text", "ids", "eqg", "eqw", "frame")
KEEP = ("notice-0", "edit-0", "article-1", "print")


def observe_check(side, root, reading):
    info = reading[side]
    if info is None:
        assert not (root / (side + ".png")).exists()
        return 0
    loaded = app.observe(root / (side + ".eqg")).marks
    assert app.card(loaded) == info
    data = reading["files"][side]
    with Image.open(c.check(root / (side + ".png"), data["image"])) as im:
        marks = app.print_run.recover(im, data["cells"])
        assert marks == loaded.ink
    if side == "answer":
        assert reading["text"] == app.spelling(loaded)
    return len(marks)


def execute(name, page, q, extra, *, cpu=False):
    folder = APPLICATION / name
    cmd = [str(CLI.resolve()), *extra, "--out", str(folder.resolve())] + (
        ["--cpu"] if cpu else []
    )
    env = dict(os.environ)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    t = perf_counter()
    with TemporaryDirectory() as cwd:
        proc = subprocess.run(
            cmd, cwd=cwd, env=env, text=True, capture_output=True, timeout=180
        )
    elapsed = perf_counter() - t
    if proc.returncode:
        print(proc.stderr[-4000:], file=sys.stderr)
        raise ValueError(f"Child failed for {name}")
    published = json.loads(proc.stdout.strip().splitlines()[-1])
    control = c.read(folder / "reading.json")
    trace = c.read(folder / "reply.json")
    stored = control["reply"]
    assert all(trace[k] == v for k, v in stored.items())
    assert Path(published["file"]) == (folder / "index.html").resolve()
    assert (
        published["answer"] == stored["text"] and published["marks"] == stored["answer"]
    )
    fields = 0
    for f, source in (("page", page), ("question", q)):
        content = app.observe(source)
        pic = content.picture()
        if content.marks is not None:
            assert app.observe(folder / (f + ".eqg")).marks.ink == content.marks.ink
            fields += 1
        if f == "page" and stored["region"]:
            assert content.marks is None
            actual = app.observe(folder / "original.eqg").marks.ink
            assert all(
                pic.crop(r).convert("RGBA").tobytes() == k.rgba
                for r, k in zip(stored["region"], actual.cells, strict=True)
            )
            pic = overlay(pic, stored["region"])
        with Image.open(folder / (f + ".png")) as im:
            assert (
                im.size == pic.size
                and im.convert("RGBA").tobytes() == pic.convert("RGBA").tobytes()
            )
    count = sum(observe_check(field, folder, trace) for field in ("answer", "original"))
    print(name, control["decision"], stored["stop"], round(elapsed, 2), flush=True)
    return dict(
        name=name,
        receipt=c.sha(folder / "reading.json"),
        wall=elapsed,
        cpu=cpu,
        fields=fields,
        answer=stored["text"],
        stop=stored["stop"],
        engine=stored["engine"],
        decision=control["decision"],
        cells=count,
        glyphs=stored["answer"],
        location=stored["span"],
    )


def examples():
    queries = c.read(REQUESTS)["cases"]
    assert len(queries) == 9
    entries = []
    for row in queries:
        page = SOURCES / (row["source"] + ".png")
        question = row["question"]
        entries.append(
            execute(
                row["name"],
                page,
                question,
                ["--page-file", str(page.resolve()), "--ask", question],
            )
        )
    for name, cpu in (("print", False), ("print-cpu", True)):
        entries.append(
            execute(
                name,
                PRINT,
                ASK,
                ["--page-file", str(PRINT.resolve()), "--ask", ASK],
                cpu=cpu,
            )
        )
    with TemporaryDirectory() as place:
        for test in TYPES:
            args = []
            for field, text in (("page", PAGE), ("ask", ASK)):
                if test == "text":
                    args.extend(["--" + field, text])
                    continue
                data = app.printed(text)
                bit = {
                    "ids": json.dumps(vocabulary().encode(text)).encode(),
                    "eqg": data.payload,
                    "eqw": pack(data.ink).payload,
                    "frame": data.ink.framed(),
                }[test]
                suffix = {"ids": "json", "frame": "png"}.get(test, test)
                source = Path(place) / (field + "." + suffix)
                source.write_bytes(bit)
                args.extend(["--" + field + "-file", str(source)])
            entries.append(execute(test, PAGE, ASK, args, cpu=True))
    for v, row in zip(entries[: len(queries)], queries, strict=True):
        assert row["name"] == v["name"]
        v["exact"] = v["stop"] in ("eos", "complete") and normal(v["answer"]) == normal(
            row["expected"]
        )
    assert len(entries) == 16
    return entries


def inspect(entries):
    from playwright.sync_api import sync_playwright

    screens = {}
    with sync_playwright() as pl:
        browser = pl.chromium.launch(
            headless=True,
            executable_path="/usr/bin/google-chrome",
            args=["--disable-gpu", "--disable-background-networking", "--no-first-run"],
        )
        version = browser.version
        for mode, w, h in (("desktop", 1320, 932), ("phone", 390, 844)):
            tab = browser.new_page(
                viewport={"width": w, "height": h}, device_scale_factor=1
            )
            tab.context.set_offline(True)
            issues = []
            tab.on("pageerror", lambda err: issues.append(str(err)))
            for case in entries:
                name = case["name"]
                root = APPLICATION / name
                tab.goto((root / "index.html").resolve().as_uri(), wait_until="load")
                dims = tab.evaluate(
                    """()=>({ok:[...document.images].every(x=>x.complete&&x.naturalWidth>0),w:document.documentElement.scrollWidth,h:document.documentElement.scrollHeight,preview:document.querySelector('h1').textContent,tag:document.querySelector('header span').textContent})"""
                )
                assert (
                    dims["ok"]
                    and dims["w"] <= w
                    and dims["preview"]
                    == (
                        "No exact spelling"
                        if case["answer"] is None
                        else case["answer"]
                    )
                )
                assert (
                    case["stop"] in dims["tag"]
                    and (
                        "EquiSymbol Lines"
                        if case["engine"] == "native"
                        else "Qwen3-VL-2B"
                    )
                    in dims["tag"]
                )
                if name in KEEP:
                    result = tab.screenshot(path=root / (mode + ".png"), full_page=True)
                    screens[name + "-" + mode] = dict(
                        sha=sha256(result).hexdigest(), width=w, height=dims["h"]
                    )
            assert not issues
            tab.close()
        browser.close()
    return dict(
        browser=version, offline=True, readings=len(entries) * 2, samples=screens
    )


def main(pin):
    c.verify(BIND)
    t, b = s.begin(
        "application",
        *BIND.keys(),
        CLI,
        "equisymbol/ask_page.py",
        "equisymbol/reading_switch.py",
        s.ROOT / "delivery.py",
        c.check(s.file("check"), pin),
    )
    assert s.read("check", pin)["verified"]
    if APPLICATION.exists():
        raise FileExistsError(APPLICATION)
    entries = examples()
    render = inspect(entries)
    data = c.pins(sorted(k for k in APPLICATION.rglob("*") if k.is_file()))
    assert (
        sum(Path(k).stat().st_size for k in data) <= 512 << 20
        and c.cost(t)["wall_s"] < 1500
    )
    same = (
        len({s.sign(r["glyphs"]) for r in entries[-len(TYPES) :]}) == 1
        and entries[-1]["glyphs"] is not None
    )
    s.end(
        "application",
        t,
        b,
        check=pin,
        render=render,
        calls=entries,
        files=data,
        exact=sum(v["exact"] for v in entries[:9]),
        complete=sum(v["stop"] in ("complete", "eos") for v in entries[:9]),
        native_channels=same,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
