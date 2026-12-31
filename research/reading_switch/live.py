"""Machine launch and browser delivery of the original local page reader."""

import base64
from contextlib import contextmanager
import http.client
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from PIL import Image
from playwright.sync_api import sync_playwright
from . import delivery as d, study as s
from .study import c

RULE = "09b87ca27afe5a58b0ad965b9674706868c2a413661dd661cb28e0c563e9b2e4"
HOST, PORT = "127.0.0.1", 8269
ORIGIN = f"http://{HOST}:{PORT}"
COMMAND = Path.home() / ".local/bin/ilm-open"
STATES = s.WORK / "clipboard"
EVIDENCE = s.BASE / "clipboard"
UI = Path("equisymbol/clipboard_ui")


def connected():
    sock = socket.socket()
    with sock:
        sock.settimeout(1)
        return sock.connect_ex((HOST, PORT)) == 0


def pid():
    raw = subprocess.check_output(["ss", "-Hlnpt", "sport", "=", "8269"], text=True)
    lines = raw.splitlines()
    assert len(lines) == 1 and HOST + ":8269" in lines[0] and "python" in raw
    return int(raw.split("pid=")[1].split(",")[0])


def control(*args, **kwargs):
    return subprocess.run(
        ["systemctl", "--user", *args],
        check=True,
        text=True,
        capture_output=True,
        **kwargs,
    ).stdout.strip()


@contextmanager
def launch(cpu, book):
    """Launch the user's command in an empty directory with its own process and memory bounds."""
    assert not connected() and COMMAND.resolve() == Path("tools/ilm-open").resolve()
    name = "cpu" if cpu else "gpu"
    unit = (
        "equisymbol-quick-open-"
        + name
        + "-"
        + os.environ["INVOCATION_ID"][:12]
        + ".service"
    )
    log = (STATES / (unit + ".log")).resolve()
    entry = Path(".local/stream-v1/HANDOFF.md")
    with TemporaryDirectory() as wd:
        tick = perf_counter()
        subprocess.run(
            [
                "systemd-run",
                "--user",
                "--quiet",
                "-u",
                unit,
                "-p",
                "MemoryMax=16G",
                "-p",
                "MemorySwapMax=0",
                "-p",
                "RuntimeMaxSec=2100s",
                "-p",
                "CPUQuota=100%",
                "-p",
                "UMask=0077",
                "-p",
                "StandardOutput=append:" + str(log),
                "-p",
                "StandardError=append:" + str(log),
                "--working-directory=" + wd,
                "taskset",
                "-c",
                "10",
                str(COMMAND),
                "--quick",
                "--url-only",
                *(["--cpu"] if cpu else []),
            ],
            check=True,
        )
        env = control("show", unit, "-p", "InvocationID", "--value")
        assert len(env) == 32
        with entry.open("a") as h:
            print("Clipboard command", unit, env, "in", wd, "at", ORIGIN, file=h)
        try:
            while perf_counter() - tick < 160:
                if (
                    log.is_file()
                    and "Open the link on this workstation" in log.read_text()
                    and connected()
                ):
                    break
                if log.is_file() and ORIGIN + "/" in log.read_text() and connected():
                    break
                if control("show", unit, "--property=ActiveState", "--value") not in (
                    "active",
                    "activating",
                ):
                    raise RuntimeError("Launch failed. See " + str(log))
                sleep(0.45)
            loaded = perf_counter() - tick
            worker = pid()
            assert (Path("/proc") / str(worker) / "cwd").resolve() == Path(
                wd
            ) and unit in Path(f"/proc/{worker}/cgroup").read_text()
            connection = http.client.HTTPConnection(HOST, PORT, timeout=10)
            try:
                connection.request("GET", "/room")
                res = connection.getresponse()
                assert (
                    res.status == 200 and json.loads(res.read())["about"]["cpu"] == cpu
                )
            finally:
                connection.close()
            assert not list(Path(wd).iterdir())
            print(name, "ready", round(loaded, 2), flush=True)
            yield
            assert pid() == worker
            memory = Path("/sys/fs/cgroup") / Path(
                f"/proc/{worker}/cgroup"
            ).read_text().strip().split("::")[-1].lstrip("/")
            peak = int((memory / "memory.peak").read_text())
            swap = int((memory / "memory.swap.peak").read_text())
            assert peak <= 16 << 30 and swap == 0 and perf_counter() - tick < 2100
            book[name] = dict(
                invocation=env,
                ready_s=loaded,
                memory_peak=peak,
                swap_peak=swap,
                requests_s=perf_counter() - tick - loaded,
            )
        finally:
            if control("show", unit, "--property=ActiveState", "--value") in (
                "active",
                "activating",
                "deactivating",
            ):
                assert (
                    control("show", unit, "--property=InvocationID", "--value") == env
                )
                control("stop", unit, timeout=40)
            assert not connected()
            with entry.open("a") as h:
                print(unit, "stopped, local port verified clear", file=h)


def download(page, sel):
    # Same published links and bytes. Pace consecutive saves like individual clicks.
    with page.expect_download(timeout=12000) as d1:
        page.locator(sel).click(delay=230)
    data = d1.value.path().read_bytes()
    d1.value.delete()
    return data


def source(k, kind, body):
    if kind == "text":
        return body
    v = d.app.printed(body)
    blob = {
        "ids": json.dumps(d.vocabulary().encode(body)).encode(),
        "eqg": v.payload,
        "eqw": d.pack(v.ink).payload,
        "frame": v.ink.framed(),
    }[kind]
    return dict(
        name=k + "." + {"ids": "json", "frame": "png"}.get(kind, kind),
        mimeType="image/png" if kind == "frame" else "application/octet-stream",
        buffer=blob,
    )


def upload(page, k, item):
    page.locator("#" + k + "-file").set_input_files(item)
    page.locator("#" + k + "-preview").wait_for(state="visible")


def setfield(page, k, item, *, clip=False):
    if clip:
        assert isinstance(item, Path) and item.suffix == ".png"
        page.locator("#" + k).focus()
        page.evaluate(
            """async data=>{
            let b=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
            await navigator.clipboard.write([new ClipboardItem({"image/png":new Blob([b],{type:"image/png"})})]);
        }""",
            base64.b64encode(item.read_bytes()).decode(),
        )
        page.keyboard.press("Control+v")
        page.locator("#" + k + "-preview").wait_for(state="visible")
    elif isinstance(item, str):
        page.locator("#" + k).fill(item)
    else:
        upload(page, k, item)


def play(page, name, old, *, save=False, errors):
    assert (
        not page.locator("#result").is_visible()
        and not page.locator("#word").text_content()
    )
    with page.expect_response(
        lambda r: r.url == ORIGIN + "/reading", timeout=120000
    ) as call:
        page.locator("#send").click()
    assert call.value.status == 200, (name, call.value.status)
    reply = call.value.json()
    page.wait_for_function(
        "!document.querySelector('#result').hidden && !document.querySelector('#send').disabled",
        timeout=25000,
    )
    obj = reply["reading"]
    snap = obj["reply"]
    assert not errors, errors
    assert page.locator("#engine").inner_text() == (
        "EquiSymbol Lines" if snap["engine"] == "native" else "Qwen3-VL-2B"
    )
    if snap["text"] is not None:
        assert page.locator("#word").text_content() == snap["text"]
    saved = download(page, "#record")
    assert json.loads(saved) == obj
    check = None
    if old:
        root = d.APPLICATION / old
        control = c.read(root / "reading.json")
        check = control == obj
        assert check, (name, s.sign(obj), s.sign(control))
    cut = None
    for what in ("original", "answer"):
        if snap[what] is None:
            assert what not in reply["images"]
            continue
        marks = reply["images"][what]
        packet = base64.b64decode(marks["eqg"], validate=True)
        ink = d.app.observe(packet).marks
        assert d.app.card(ink) == snap[what] and not ink.corrections
        preview = base64.b64decode(marks["png"], validate=True)
        with Image.open(BytesIO(preview)) as image:
            assert d.app.print_run.recover(image, marks["cells"]) == ink.ink
        if old:
            assert packet == (root / (what + ".eqg")).read_bytes()
            assert preview == (root / (what + ".png")).read_bytes()
        if what == "answer" or snap["span"] is not None:
            for kind, raw in (("png", preview), ("eqg", packet)):
                got = download(page, "#strip-" + what + ' a[download$=".' + kind + '"]')
                assert got == raw
                if what == "answer" and kind == "eqg":
                    cut = got
    page.wait_for_function(
        "Array.from(document.querySelectorAll('img[src]')).every(im=>im.complete&&im.naturalWidth>0)"
    )
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    shot = None
    if save:
        shot = EVIDENCE / (name + ".png")
        page.screenshot(path=shot, full_page=True)
        page.locator("#zoom").click()
        assert page.locator("#focus").is_visible()
        page.keyboard.press("Escape")
    return dict(
        name=name,
        compared=old,
        matched=check,
        result=s.sign(obj),
        answer=snap["answer"],
        engine=snap["engine"],
        decision=obj["decision"],
        stop=snap["stop"],
        inference_ms=reply["inference_ms"],
        screenshot=c.sha(shot) if shot else None,
    ), cut


def trials(p, cpu, mode):
    who = ("cpu" if cpu else "gpu") + "-" + mode + "-"
    viewport = (
        dict(width=1360, height=900)
        if mode == "desktop"
        else dict(width=390, height=844)
    )
    tab = p.new_page(
        viewport=viewport,
        locale="zh-CN" if mode == "phone" else "en-US",
        accept_downloads=True,
    )
    tab.set_default_timeout(15000)
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.route(
        "**/*",
        lambda r: r.continue_()
        if r.request.url.startswith(ORIGIN + "/")
        else r.abort(),
    )
    tab.context.grant_permissions(["clipboard-read", "clipboard-write"], origin=ORIGIN)
    tab.goto(ORIGIN + "/")
    tab.locator("#connection.live").wait_for()
    rows = []

    def test(label, old, save=False):
        print("reader", who + label, flush=True)
        row, out = play(tab, who + label, old, save=save, errors=errors)
        rows.append(row)
        return out

    def clear():
        tab.locator("#reset").click()
        assert not tab.locator("#result").is_visible()

    if not cpu:
        qs = {r["name"]: r for r in c.read(d.REQUESTS)["cases"]}
        for i in range(3):
            one, two = qs[f"notice-{i}"], qs[f"edit-{i}"]
            assert one["question"] == two["question"]
            clear()
            setfield(tab, "question", one["question"])
            setfield(tab, "page", d.SOURCES / "notice.png", clip=i == 0)
            test(one["name"], one["name"], i == 0)
            setfield(tab, "page", d.SOURCES / "edit.png")
            assert tab.locator("#question").input_value() == one["question"]
            test(two["name"], two["name"], i == 0)
        clear()
        setfield(tab, "page", d.SOURCES / "article.png")
        for i in range(3):
            row = qs[f"article-{i}"]
            setfield(tab, "question", row["question"])
            test(row["name"], row["name"], i == 1)
    clear()
    setfield(tab, "page", d.PRINT)
    setfield(tab, "question", d.ASK)
    cut = test("print", "print-cpu" if cpu else "print", True)
    assert cut
    before = rows[-1]["answer"]
    setfield(
        tab,
        "question",
        dict(name="answer.eqg", mimeType="application/octet-stream", buffer=cut),
    )
    test("returned", None)
    clear()
    setfield(tab, "page", d.PRINT)
    ask = d.app.printed(d.ASK)
    pic = d.app.png(d.app.print_run.proof(ask.ink)[0])
    setfield(
        tab, "question", dict(name="question.png", mimeType="image/png", buffer=pic)
    )
    test("pictured", None)
    for case in d.TYPES:
        clear()
        for k, x in [("question", d.ASK), ("page", d.PAGE)]:
            setfield(tab, k, source(k, case, x))
        test(case, case if cpu else None)
    assert len({s.sign(r["answer"]) for r in rows[-len(d.TYPES) :]}) == 1
    assert before
    clear()
    setfield(
        tab, "page", dict(name="wrong.png", mimeType="image/png", buffer=b"not a page")
    )
    setfield(tab, "question", d.ASK)
    with tab.expect_response(lambda r: r.url == ORIGIN + "/reading") as bad:
        tab.locator("#send").click()
    assert bad.value.status == 400
    tab.locator("#notice").wait_for(state="visible")
    assert not tab.locator("#result").is_visible()
    clear()
    assert not errors, errors
    tab.close()
    print(who, len(rows), flush=True)
    return rows


def main(pin):
    os.sched_setaffinity(0, {11})
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    t, b = s.begin(
        "clipboard",
        c.check(s.BASE / "clipboard.md", RULE),
        c.check(s.file("application"), pin),
        s.ROOT / "live.py",
        s.ROOT / "delivery.py",
        "tools/ilm-open",
        "equisymbol/immediate.py",
        "equisymbol/ask_page.py",
        "equisymbol/reading_switch.py",
        *sorted(UI.glob("*")),
    )
    ref = s.read("application", pin)
    c.verify(ref["files"])
    for row in ref["calls"]:
        c.check(d.APPLICATION / row["name"] / "reading.json", row["receipt"])
    c.verify(d.BIND)
    assert int(c.cost(t)["memory.max"]) <= 3 << 30
    STATES.mkdir()
    EVIDENCE.mkdir()
    record = {}
    runs = []
    for cpu in (False, True):
        with launch(cpu, record):
            with sync_playwright() as pl:
                chromium = pl.chromium.launch(
                    headless=True,
                    executable_path="/usr/bin/google-chrome",
                    args=[
                        "--disable-gpu",
                        "--disable-background-networking",
                        "--no-first-run",
                    ],
                )
                version = chromium.version
                for ui in ("desktop", "phone"):
                    runs += trials(chromium, cpu, ui)
                chromium.close()
    assert not connected()
    measured = sum(a["matched"] is True for a in runs)
    assert measured == 32 and len(runs) == 50
    assert (
        sum(p.stat().st_size for path in (STATES, EVIDENCE) for p in path.iterdir())
        < 500 << 20
    )
    s.end(
        "clipboard",
        t,
        b,
        application=pin,
        measured=measured,
        count=len(runs),
        runs=runs,
        service=record,
        version=version,
        released=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
