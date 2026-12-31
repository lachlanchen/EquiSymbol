"""Exercise the installed command, including batch and browser output, outside its checkout."""

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from research.reading_switch import live
from research.reading_switch.live import d, sync_playwright
from research.quick_reading import measure as m
from research.unread_print import media
from research.visual_dialogue import common as c

ROOT = Path("research/page_view")
BASE = c.BASE / "viewer"
D = c.HOME / "viewer"
INST = Path.home() / ".local/bin/ilm-view"
RULE = "a3c6f4bf7ba2368d011a1b02f02706a7fac42236fe182138346456960765ca3b"
TYPES = ("text", "ids", "eqg", "eqw", "frame", "pictures", "mixed")
LINK = Path("tools/ilm-view")
NOTE = c.HOME / "HANDOFF.md"
FILES = ("report.jsonl", "paper", "saved")


def examples():
    plan = c.check(BASE / "protocol.md", RULE).read_text()
    data = []
    for line in plan.splitlines():
        a = re.fullmatch(
            r"\| \[[^\]]+\]\(\.\./([^/]+)/\) \| ([^|]+) \| ([^|]+) \|", line
        )
        if a:
            topic, q, ref = a.groups()
            p = (
                (c.BASE / topic / "README.md")
                .read_text()
                .splitlines()[2]
                .replace("**", "")
            )
            assert ref in p
            data.append(dict(topic=topic, passage=p, q=q, gold=ref))
    assert len(data) == 12
    return data


def inputs(rows, wd):
    files = wd / "paper"
    files.mkdir()
    fonts = media.fonts()
    # Preserve the mathematical minus in the reported interval. The
    # installed English font lacks it. Chromium has a sans fallback.
    assert 0x2212 in fonts["zh"]
    codes = fonts["en"] | {0x2212}
    with sync_playwright() as client:
        env = client.chromium.launch(headless=True)
        try:
            screens = [media.room(env, "en", k) for k in (True, False)]
            for j, row in enumerate(rows):
                path = files / str(j)
                path.mkdir()
                pg = screens[(j // 2) % 2]
                for name, text in (("page", row["passage"]), ("ask", row["q"])):
                    raw = media.printed(pg, text, codes)
                    if not raw:
                        raise ValueError("Cannot print " + row["topic"])
                    (path / (name + ".png")).write_bytes(raw[0])
                    for kind in TYPES[1:5]:
                        part = live.source(name, kind, text)
                        (path / (kind + "-" + part["name"])).write_bytes(part["buffer"])
        finally:
            env.close()


def bulk(rows):
    requests = []
    for j, r in enumerate(rows):
        for style in TYPES:
            record = {}
            for field, text in (("page", r["passage"]), ("ask", r["q"])):
                if style == "text" or (style == "mixed" and field == "ask"):
                    record[field] = text
                    continue
                suffix = {"ids": "json", "eqg": "eqg", "eqw": "eqw"}.get(style, "png")
                head = "" if style in ("pictures", "mixed") else style + "-"
                record[field + "_file"] = f"paper/{j}/{head}{field}.{suffix}"
            requests.append(record)
    return requests


def archived(home):
    prior = m.s.old.read("lines", m.s.REFERENCE)
    calls, data = m.original.queries(prior["render"])
    seen = Counter()
    prev = {
        m.stamp(a["ref"]): a["reply"]
        for a in m.s.old.rows(prior, "lines.jsonl.gz")
        if a["part"] == "intact"
    }
    entries = []
    for row in calls["intact"]:
        key = (row["corpus"], row["view"])
        if seen[key] >= 2:
            continue
        case = {}
        for name, field in (("page", "page"), ("ask", "question")):
            path = home / (str(row[field]) + ".png")
            path.write_bytes(data[row[field]])
            case[name + "_file"] = path.name
        seen[key] += 1
        entries.append((case, prev[m.stamp(row)]))
    assert len(entries) == 8
    return entries


def visible(root):
    reply = c.read(root / "reading.json")["reply"]
    for k in ("original", "answer"):
        if reply[k] is not None:
            data = (root / (k + ".eqg")).read_bytes()
            assert c.digest(data) == reply[k]["sha"]
            assert d.app.card(d.app.observe(data).marks) == reply[k]
    return {
        k: reply[k] for k in ("text", "stop", "answer", "original", "region", "span")
    }


def run(args, wd, code=0):
    start = perf_counter()
    res = subprocess.run(args, cwd=wd, capture_output=True, text=True, timeout=900)
    if res.returncode != code:
        print("exit", res.returncode, "for", args[0], res.stderr[-820:], flush=True)
        raise RuntimeError("Failed local process")
    return res, perf_counter() - start


def command(ex, wd):
    requests = bulk(ex)
    historic = archived(wd)
    # The next real request must not take the malformed entry's number.
    manifest = wd / FILES[0]
    manifest.write_text(
        "\n".join(map(json.dumps, requests + [{"ask": 123}] + [k for k, v in historic]))
        + "\n"
    )
    place = wd / "empty"
    place.mkdir()
    result, span = run(
        [INST, "--batch", "../" + FILES[0], "--out", "../saved"], place, 2
    )
    lines = [json.loads(x) for x in result.stdout.splitlines()]
    assert len(lines) == len(requests) + 1 + len(historic)
    assert [x["row"] for x in lines] == list(range(1, len(lines) + 1))
    assert lines[len(requests)]["stop"] == "input_or_file_error"
    info = json.loads(result.stderr.strip().splitlines()[-1])
    checks = []
    for i, (_, prev) in enumerate(historic, len(requests) + 2):
        r = visible(wd / "saved" / f"{i:06d}")
        predicted = dict(
            text=r["text"],
            stop=r["stop"],
            raw=r["original"]["sha"],
            reading=r["answer"]["sha"],
        )
        checks.append(prev == predicted)
    table = []
    gallery = BASE / "reports"
    gallery.mkdir()
    for i, exm in enumerate(ex):
        base = None
        for j, kind in enumerate(TYPES):
            pos = i * len(TYPES) + j
            target = wd / "saved" / f"{pos+1:06d}"
            item = visible(target)
            assert (
                item["text"] == lines[pos]["answer"]
                and item["answer"] == lines[pos]["marks"]
            )
            if j == 0:
                base = item
            if kind in ("mixed", "pictures"):
                folder = gallery / (str(i + 1).zfill(2) + "-" + kind)
                shutil.copytree(target, folder)
                (folder / "input.png").write_bytes(
                    (wd / "paper" / str(i) / "page.png").read_bytes()
                )
                if kind == "pictures":
                    (folder / "prompt.png").write_bytes(
                        (wd / "paper" / str(i) / "ask.png").read_bytes()
                    )
            table.append(
                dict(
                    index=i,
                    kind=kind,
                    topic=exm["topic"],
                    q=exm["q"],
                    gold=exm["gold"],
                    same_as_text=item == base,
                    exact=item["stop"] == "complete"
                    and d.normal(item["text"]) == d.normal(exm["gold"]),
                    answer=item["text"],
                    sha=(item["answer"] or {}).get("sha"),
                    status=item["stop"],
                )
            )
    single, seconds = run(
        [
            INST,
            "--page-file=../paper/0/page.png",
            "--ask-file",
            "../paper/0/ask.png",
            "--out",
            "example",
        ],
        place,
    )
    assert json.loads(single.stdout)["stop"] == lines[TYPES.index("pictures")]["stop"]
    match = visible(place / "example") == visible(gallery / "01-pictures")
    cpu, old = run(
        [
            Path.home() / ".local/bin/ilm-ask",
            "--cpu",
            "--page-file",
            os.path.relpath(d.PRINT, place),
            "--ask-file="
            + os.path.relpath(d.APPLICATION / "print-cpu/question.eqg", place),
            "--out=relative",
        ],
        place,
    )
    assert json.loads(cpu.stdout)["engine"] == "native"
    control = visible(place / "relative") == visible(d.APPLICATION / "print-cpu")
    notes = dict(
        seconds=span,
        commands=len(lines),
        malformed=1,
        metrics=info,
        archived=checks,
        first_single=match,
        first_cold=seconds,
        relative_cpu=control,
        relative_s=old,
        rows=table,
        correct={k: sum(x["exact"] for x in table if x["kind"] == k) for k in TYPES},
        same_stream=sum(x["same_as_text"] for x in table if x["kind"] in TYPES[:5]),
    )
    return notes


@contextmanager
def website(cwd):
    assert not live.connected()
    with (D / "local.log").open("xb") as out:
        proc = subprocess.Popen([INST, "--serve"], cwd=cwd, stdout=out, stderr=out)
        try:
            with NOTE.open("a") as f:
                print(
                    "ilm-view --serve",
                    proc.pid,
                    os.environ["INVOCATION_ID"],
                    live.ORIGIN,
                    file=f,
                )
            start = perf_counter()
            while not live.connected():
                if proc.poll() is not None or perf_counter() - start > 150:
                    raise RuntimeError("Loopback startup")
                sleep(0.25)
            worker = live.pid()
            assert (
                Path(f"/proc/{worker}/cwd").resolve() == cwd
                and Path(f"/proc/{worker}/cgroup").read_text()
                == Path("/proc/self/cgroup").read_text()
            )
            yield perf_counter() - start
            assert live.pid() == worker
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(10)
            assert not live.connected()
            with NOTE.open("a") as f:
                print("ilm-view", proc.pid, "exited and port clear", file=f)


def ui(samples, wd):
    out = []
    with website(wd) as latency, sync_playwright() as client:
        browser = client.chromium.launch(headless=True)
        try:
            for mode in ("desktop", "phone"):
                page = browser.new_page(
                    viewport=dict(width=1360, height=900)
                    if mode == "desktop"
                    else dict(width=390, height=844),
                    locale="en-US" if mode == "desktop" else "zh-CN",
                    accept_downloads=True,
                )
                page.set_default_timeout(20000)
                errors = []
                requests = []
                page.on(
                    "response",
                    lambda r: requests.append(r)
                    if r.url == live.ORIGIN + "/reading"
                    else None,
                )
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.route(
                    "**/*",
                    lambda r: r.continue_()
                    if r.request.url.startswith(live.ORIGIN + "/")
                    else r.abort(),
                )
                page.goto(live.ORIGIN + "/")
                page.locator("#connection.live").wait_for()
                for i, row in enumerate(samples):
                    page.locator("#reset").click()
                    live.setfield(page, "page", wd / "paper" / str(i) / "page.png")
                    live.setfield(page, "question", row["q"])
                    it, answer = live.play(page, f"{mode}-{i+1}", None, errors=errors)
                    cover = BASE / "reports" / (str(i + 1).zfill(2) + "-mixed")
                    actual = c.read(cover / "reading.json")
                    assert it["engine"] == "native"
                    expected = actual["reply"]["answer"]
                    sha = c.digest(answer) if answer else None
                    record = requests[i].json()["reading"]
                    same = it["result"] == live.s.sign(actual)
                    reported = visible(cover)
                    ok = all(
                        record["reply"][key] == value for key, value in reported.items()
                    ) and sha == (expected or {}).get("sha")
                    out.append(
                        dict(
                            index=i,
                            layout=mode,
                            match=ok,
                            same_record=same,
                            sha=sha,
                            seconds=it["inference_ms"] * 0.001,
                        )
                    )
                    if i == 0:
                        page.screenshot(path=cover / (mode + ".png"), full_page=True)
                page.close()
        finally:
            browser.close()
    return dict(launch=latency, returns=out)


def main(pin):
    t = c.start()
    os.umask(0o077)
    assert (
        not live.connected()
        and int(c.cost(t)["memory.max"]) <= 16 << 30
        and pin == RULE
    )
    assert LINK.resolve() == INST.resolve()
    records = examples()
    binding = c.pins(
        [
            c.check(BASE / "protocol.md", pin),
            ROOT / "check.py",
            LINK,
            "equisymbol/page_view.py",
            "equisymbol/view_cli.py",
            "equisymbol/immediate.py",
            *live.UI.glob("reader.*"),
            live.UI / "index.html",
            "equisymbol/line_replay.py",
            "equisymbol/screen_rgb.cpp",
            "research/unread_print/media.py",
            "research/reading_switch/live.py",
            "research/reading_switch/delivery.py",
            *d.BIND,
            *[c.BASE / x["topic"] / "README.md" for x in records],
        ]
    )
    D.mkdir(mode=0o700)
    with TemporaryDirectory(dir=D.resolve()) as path:
        work = Path(path)
        inputs(records, work)
        batch = command(records, work)
        web = ui(records, work)
    c.verify(binding)
    parity = (
        all(batch["archived"])
        and batch["same_stream"] == 60
        and batch["first_single"]
        and batch["relative_cpu"]
    )
    ok = (
        parity and len(web["returns"]) == 24 and all(r["match"] for r in web["returns"])
    )
    assert not live.connected()
    files = c.pins(x for x in (BASE / "reports").rglob("*") if x.is_file())
    rec = dict(
        stage="check",
        bindings=binding,
        files=files,
        batch=batch,
        web=web,
        qualified=ok,
        resources=c.cost(t),
    )
    assert rec["resources"]["memory.swap.peak"] == "0"
    sha = c.save(BASE / "check.json", rec)
    print("check", sha, ok, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
