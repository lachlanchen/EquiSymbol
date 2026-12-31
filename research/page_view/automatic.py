"""Check that an existing picture or stream has the same reading in the batch and live desk."""

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import sys
import subprocess
from equisymbol import page_auto
from research.ink_choice import study as ic
from . import check as test
from .check import c, d, live, sync_playwright, NOTE, D, INST, BASE

RULE = "3d79b2b6d42cfd9ef48631b0596b593cb935a956647fe38e1b49884f4e5729fb"
PREVIOUS = "7c17acca3bc8e472c979c2b9bdf7bd28d273c9d2a29b759a971bd499e0f24fa4"
OUT = BASE / "automatic"
NAMES = ("text", "assignment", "question", "engine", "score")


@contextmanager
def website(cwd):
    assert not live.connected()
    with (D / "auto.log").open("xb") as out:
        proc = subprocess.Popen(
            [INST, "--auto", "--serve"], cwd=cwd, stdout=out, stderr=out
        )
        try:
            with NOTE.open("a") as f:
                print(
                    "ilm-view --auto --serve",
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


def cases():
    entries = []
    for x in c.read(d.REQUESTS, d.BIND[d.REQUESTS])["cases"]:
        entries.append(
            (
                x["name"],
                d.SOURCES / (x["source"] + ".png"),
                x["question"],
                x["expected"],
            )
        )
    for i, r in enumerate(test.examples(), 1):
        entries.append(
            (
                f"{i:02d}-mixed",
                BASE / "reports" / f"{i:02d}-mixed" / "input.png",
                r["q"],
                r["gold"],
            )
        )
    for i, r in enumerate(test.examples(), 1):
        entries.append((f"{i:02d}-typed", r["passage"], r["q"], r["gold"]))
    return entries


def compare(batch, report):
    keys = ("engine", "text", "answer", "original", "stop", "span", "region", "ids")
    return batch["decision"] == report["decision"] and all(
        batch["reply"][k] == report["reply"][k] for k in keys
    )


def check_cli(records, folder, weights):
    cases = [
        dict(page_file=str(p.resolve()), ask=q)
        if isinstance(p, Path)
        else dict(page=p, ask=q)
        for id, p, q, _ in records
    ]
    (folder / "items.jsonl").write_text("\n".join(map(json.dumps, cases)) + "\n")
    proc, seconds = test.run(
        [INST, "--auto", "--batch", "items.jsonl", "--out", str(OUT.resolve())], folder
    )
    stats = [json.loads(x) for x in proc.stdout.splitlines() if x.startswith("{")]
    assert len(stats) == len(cases)
    eye = page_auto.ink_choice.restore("photo", page_auto.PHOTO, "cpu")
    summaries = []
    delta = 0.0
    for j, ((name, p, q, ref), obj) in enumerate(zip(records, stats, strict=True), 1):
        root = OUT / f"{j:06d}"
        raw = test.visible(root)
        saved = c.read(root / "reading.json")
        fields = c.read(root / "reply.json")
        assert (
            obj["row"] == j
            and obj["answer"] == raw["text"]
            and obj["marks"] == raw["answer"]
        )
        assert fields["answer"] == raw["answer"]
        for key in ("original", "answer"):
            d.observe_check(key, root, fields)
        if isinstance(p, Path):
            value = eye.measure(d.app.observe(p).source)
            delta = max(delta, abs(value - saved["logit"]))
            agreement = (value > 0) == (saved["logit"] > 0)
            assert (saved["logit"] > 0) == (saved["decision"] == "scan")
            assert (saved["decision"] in ("scan", "rejected")) == (
                obj["engine"] == "general"
            )
        else:
            assert (
                saved["logit"] is None
                and saved["decision"] == "marks"
                and obj["engine"] == "native"
            )
            agreement = (
                weights[name]["sha"] == (raw["answer"] or {}).get("sha")
                and weights[name]["status"] == raw["stop"]
                and weights[name]["answer"] == raw["text"]
            )
        exact = raw["stop"] in ("eos", "complete") and d.normal(
            raw["text"]
        ) == d.normal(ref)
        summaries.append(
            dict(
                name=name,
                returned=raw["text"],
                question=q,
                expected=ref,
                engine=obj["engine"],
                seconds=obj["seconds"],
                exact=exact,
                matched=agreement,
                stop=raw["stop"],
            )
        )
    return dict(
        calls=summaries,
        all_s=seconds,
        logit_error=delta,
        selected=Counter(x["engine"] for x in summaries[:21]),
        published=sum(x["exact"] for x in summaries[:9]),
        reports=sum(x["exact"] for x in summaries[9:21]),
        direct=sum(x["exact"] for x in summaries[21:]),
    )


def browser(records, wd):
    views = []
    with website(wd) as startup, sync_playwright() as tool:
        agent = tool.chromium.launch(headless=True)
        try:
            for viewport in ("desktop", "phone"):
                tab = agent.new_page(
                    accept_downloads=True,
                    locale="zh-CN" if viewport == "phone" else "en-US",
                    viewport=dict(width=390, height=844)
                    if viewport == "phone"
                    else dict(width=1360, height=900),
                )
                errors = []
                responses = []
                tab.route(
                    "**/*",
                    lambda r: r.continue_()
                    if r.request.url.startswith(live.ORIGIN + "/")
                    else r.abort(),
                )
                tab.on(
                    "response",
                    lambda r: responses.append(r)
                    if r.url == live.ORIGIN + "/reading"
                    else None,
                )
                tab.on("pageerror", lambda error: errors.append(str(error)))
                tab.goto(live.ORIGIN + "/")
                tab.locator("#connection.live").wait_for()
                for j, (name, p, q, ref) in enumerate(records[:21]):
                    tab.locator("#reset").click()
                    live.setfield(tab, "page", p)
                    live.setfield(tab, "question", q)
                    result, packet = live.play(tab, name, None, errors=errors)
                    now = responses[j].json()["reading"]
                    before = c.read(OUT / f"{j+1:06d}" / "reading.json")
                    assert result["result"] == live.s.sign(now)
                    sha = c.digest(packet) if packet else None
                    ok = compare(before, now) and sha == (
                        before["reply"]["answer"] or {}
                    ).get("sha")
                    if j in (0, 9):
                        tab.screenshot(
                            path=OUT / f"{j+1:06d}" / (viewport + ".png"),
                            full_page=True,
                        )
                    views.append(
                        dict(
                            mode=viewport,
                            name=name,
                            engine=result["engine"],
                            match=ok,
                            exact_record=now == before,
                            inference_ms=result["inference_ms"],
                        )
                    )
                tab.close()
        finally:
            agent.close()
    return dict(ready_s=startup, returns=views)


def main(pin):
    os.umask(0o077)
    start = c.start()
    assert int(c.cost(start)["memory.max"]) <= 16 << 30
    assert not live.connected() and INST.resolve() == test.LINK.resolve()
    assert pin == "40c4990025fb3615081178a418e81a4b58a5074e90e52052f3901ba247cb868c"
    record = c.read(BASE / "check.json", pin)
    assert record["qualified"]
    c.verify(record["bindings"])
    c.verify(record["files"])
    past = ic.read("check", PREVIOUS)
    assert past["qualified"] and not past["qualified_direct"]
    public = c.pins(
        [
            *record["bindings"],
            test.ROOT / "automatic.py",
            "equisymbol/page_auto.py",
            ic.NET,
            c.check(ic.file("check"), PREVIOUS),
            c.check(BASE / "automatic.md", RULE),
            c.check(BASE / "check.json", pin),
        ]
    )
    expected = {
        f'{row["index"]+1:02d}-typed': row
        for row in record["batch"]["rows"]
        if row["kind"] == "text"
    }
    rows = cases()
    assert len(rows) == 33 and len(expected) == 12
    with TemporaryDirectory(dir=D.resolve()) as work:
        home = Path(work)
        trial = check_cli(rows, home, expected)
        ui = browser(rows, home)
    assert not live.connected()
    c.verify(public)
    files = c.pins(x for x in OUT.rglob("*") if x.is_file())
    assert sum(Path(name).stat().st_size for name in files) < 512 << 20
    passed = (
        all(x["matched"] for x in trial["calls"])
        and all(x["match"] for x in ui["returns"])
        and len(ui["returns"]) == 42
    )
    cost = c.cost(start)
    assert cost["memory.swap.peak"] == "0"
    result = dict(
        stage="automatic",
        bindings=public,
        previous=pin,
        files=files,
        qualified=passed,
        cli=trial,
        browser=ui,
        cost=cost,
    )
    print("automatic", c.save(BASE / "automatic.json", result), passed, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
