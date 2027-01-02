"""One busy-lease check and one workstation check. No answer substitution."""

from collections import Counter
import fcntl
import gzip
import json
from pathlib import Path
import os
import sys
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from research.vision_paths import gpu_lock
from tools.ready_studio import install
from . import workspace as w
from .workspace import c, E

SOURCES = "79b63cd71a558e0644cf739dbfa9530e6864be9b31fc084adc3d1af4815e2c4f"
CPU = "6ab75dd9e452e6f710f4e21d253907a9f9d6adfddcfe8965a3c39fe4f27c0e2b"


def replay(pg, url):
    held = c.read(c.BASE / "museum-screens/reservation.json", SOURCES)
    ref = c.read(c.BASE / "coherent-reading/outputs.json", CPU)

    def verified(k):
        return c.check(c.HOME / "coherent-reading" / k, ref["files"][k])

    with gzip.open(verified("readings.jsonl.gz")) as f:
        ledger = [r for r in map(json.loads, f) if r["case"]["part"] == "museum"]
    assert len(ledger) == 96
    pages = {
        s["id"]: c.check(
            c.HOME / "museum-screens" / (s["id"] + ".png"), s["file"]
        ).read_bytes()
        for s in held["sources"]
    }
    sources = {s["id"]: s for s in held["sources"]}
    assert len(pages) == 24
    same = Counter()
    limits = {k: Counter() for k in ("original", "exchanged")}
    packets = []
    latency = []
    with ZipFile(verified("layers.zip")) as archive:
        for row in ledger:
            case = row["case"]
            name = case["id"]
            prompt = sources[name]["queries"][case["side"]]
            donor = case["donor"]
            target = sources[name]["donor"] if donor else name
            picture = pages[target]
            assert (
                case["pid"] == target
                and c.digest(prompt.encode()) == case["q"]
                and c.digest(picture) == case["p"]
            )
            start = perf_counter()
            response = w.call(
                pg,
                url,
                dict(
                    mode="answer",
                    layout="quick-rows",
                    p=w.file(picture),
                    q=dict(kind="text", value=prompt),
                ),
            )
            latency.append(perf_counter() - start)
            raw = w.authentic(response)
            earlier = archive.read(row["layer"] + ".eqr")
            assert c.digest(earlier) == row["layer"]
            rec = row["result"]
            trace = response["trace"]
            assert trace["path"] == "quick" and not trace["writer_loaded"]
            checks = dict(
                encoded=raw == earlier,
                pixels=w.PairedStrip.loads(earlier) == w.PairedStrip.loads(raw),
                text=response["answer"]["text"] == rec["text"],
                span=trace["bounds"] == rec["bounds"],
                support=abs(trace["support"] - rec["support"]) <= 1e-6,
            )
            same.update(checks)
            key = "exchanged" if donor else "original"
            limits[key].update(n=1, weak=trace["accepted"] is not True)
            packets.append(
                dict(
                    index=row["index"],
                    sha=c.digest(raw),
                    previous=row["layer"],
                    tests=checks,
                )
            )
            if len(packets) % 24 == 0:
                print("reopened", len(packets), dict(same), flush=True)
    assert all(v["n"] == 48 for v in limits.values())
    return dict(
        total=len(ledger),
        same=dict(same),
        support=limits,
        seconds=sum(latency),
        median_seconds=median(latency),
        cases=packets,
        requests=SOURCES,
        comparison=CPU,
        passed=all(same[k] == 96 for k in ("text", "span", "pixels")),
    )


def swap(pg, url, prior, ledger):
    w.prepare(pg, 0)
    start = perf_counter()
    first = w.send(pg)
    elapsed = perf_counter() - start
    a = prior["previous"]["notice0"]
    for name in ("source", "question", "answer", "citation"):
        assert c.digest(w.packet(first[name])) == a[name]["sha"]
    start = perf_counter()
    pg.click("#clear")
    pg.click('[data-mode="work"]')
    pg.locator("#p-text").fill(ledger["authored_problem"])
    calc = w.send(pg)
    gold = ledger["cases"]["problem"]
    assert w.packet(calc["source"]) and calc["source"]["sha"] == gold["source"]
    assert (
        calc["answer"]["text"] == gold["display"]
        and calc["answer"]["sha"] == gold["answer"]
    )
    assert calc["trace"]["writing"]["stop"] == gold["stop"]
    check = w.reuse(pg, w.packet(calc["answer"]))
    saved = c.BASE / "phrase-ink/examples/desktop-source.eqr"
    target = prior["previous"]["translation"]
    answer = w.call(
        pg,
        url,
        dict(
            p=w.file(c.check(saved, target["source"]["sha"]).read_bytes()),
            mode="translate",
        ),
    )
    assert (
        answer["answer"]["sha"] == target["answer"]["sha"]
        and answer["trace"]["translation"]["complete"]
    )
    translated = w.packet(answer["answer"])
    reopen = w.call(pg, url, dict(p=w.file(translated), mode="read"))
    assert translated == w.packet(reopen["source"])
    w.prepare(pg, 0)
    final = w.send(pg)
    for field in ("source", "answer", "question", "citation"):
        assert w.packet(final[field]) == w.packet(first[field])
    small = w.send(pg, True)
    assert small["trace"]["writer_loaded"]
    return dict(
        first_seconds=elapsed,
        other_seconds=perf_counter() - start,
        answer=first["answer"]["sha"],
        translation=c.digest(translated),
        calculation=check,
        quick_again=c.digest(w.authentic(small)),
        retained=True,
    )


def run(exe, mode, d):
    screen = {}
    kit = c.read(w.KIT / "check.json", install.CHECK)
    trial = c.read(w.EXAMPLES / "trial.json", kit["trial"])
    shell = c.read(w.KIT / "terminal.json", w.SEAL)
    d.update(kit=install.CHECK, trial=kit["trial"], terminal=w.SEAL)
    with w.actual(exe, d) as (br, url, opened):
        quick = {}
        for index, lang in enumerate(("en", "zh")):
            with w.page(br, url, lang, d) as pg:
                screen[lang], quick[lang] = w.simple(pg, index, mode == "cpu")
                if index == 0:
                    d["through_reuse_s"] = perf_counter() - opened
        d["quick"] = quick
        if mode == "cpu":
            with w.page(br, url, "en", d) as pg:
                d["retained"] = replay(pg, url)
        else:
            with w.page(br, url, "en", d) as pg:
                d["swap"] = swap(pg, url, trial, shell)
            assert quick["en"]["reused"] == d["swap"]["quick_again"]
            from research.illustrated_port.launch import contents

            for lang, x, y in (("en", 1360, 955), ("zh", 390, 846)):
                errors, traffic = [], Counter()
                raw = (w.EXAMPLES / "camera" / (lang + "-0.png")).read_bytes()
                _, result = contents(br, trial, lang, x, y, errors, traffic, url, raw)
                assert result["answer"] == shell["cases"][lang]["answer"]
                assert not errors and traffic["outside"] == 0
                d["local_requests"] += traffic["local"]
                d.setdefault("illustrated", {})[lang] = result
    assert d["cuda"] == (mode == "writer")
    return screen


def main(mode, pin):
    os.umask(0o077)
    assert mode in ("cpu", "writer") and not (E / (mode + ".json")).exists()
    start = c.timeline()
    base = c.cost(start)
    assert (
        len(base["cores"]) == 1
        and base["memory.swap.max"] == "0"
        and int(base["memory.max"]) <= 14 << 30
    )
    c.check(E / "protocol.md", w.PLAN)
    api = [Path("tools/ready_studio"), Path("research/ready_studio")]
    b = c.pins(
        [
            E / "protocol.md",
            Path("research/illustrated_port/launch.py"),
            *[
                p
                for root in api
                for p in sorted(root.iterdir())
                if p.is_file() and p.suffix in (".py", ".css", ".js")
            ],
        ]
    )
    exe, overlay = install.assemble()
    if mode == "cpu":
        assert pin == w.PLAN
    else:
        prior = c.read(E / "cpu.json", pin)
        assert prior["overlay"] == overlay and prior["verified"]
    doc = dict(stage=mode, prior=pin, overlay=overlay, bindings=b)
    with gpu_lock().open("a+b") as hold:
        # The CPU check intentionally faces contention on the project lease.
        try:
            fcntl.flock(hold, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            assert mode == "cpu"
        else:
            if mode == "writer":
                fcntl.flock(hold, fcntl.LOCK_UN)
        images = run(exe, mode, doc)
    c.verify(b)
    doc.update(
        cost=c.cost(start), verified=mode == "writer" or doc["retained"]["passed"]
    )
    assert doc["cost"]["wall_s"] < 1800 and doc["cost"]["memory.swap.peak"] == "0"
    if mode == "cpu":
        for lang, png in images.items():
            doc["quick"][lang]["view"] = c.install(
                E / (lang + ".png"), lambda f: f.write(png)
            )
    pin = c.save(E / (mode + ".json"), doc)
    assert doc["verified"]
    print(mode, pin, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
