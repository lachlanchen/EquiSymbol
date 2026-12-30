"""First original in each collection, same-device CLI and local browser evidence."""

from __future__ import annotations
import os
import sys
import json
from time import perf_counter
import subprocess
from playwright.sync_api import sync_playwright
from . import emit as e, seal
from .emit import s, c, cap
from .grade import stored

OUT = e.A / "delivery.json"
WORK = e.W / "fresh"


def first(cases, rows):
    by = {(r["index"], r["side"]): r for r in rows}
    roster = [
        by[next(x["index"] for x in cases if x["dataset"] == k), "original"]
        for k, _, _ in s.KINDS
    ]
    samples = {}
    for r in sorted(rows, key=lambda x: (x["side"] != "original", x["index"])):
        samples.setdefault("emitted" if r["complete"] else "missing", r["ordinal"])
    return roster, samples


def run_one(row, seal_record, weight, question):
    source = s.img(row["source"])
    dest = WORK / str(row["ordinal"])
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "questions.json").write_text(
        json.dumps([question], ensure_ascii=False), encoding="utf8"
    )
    out = dest / "shown"
    command = [
        sys.executable,
        "-B",
        "-m",
        "equisymbol.scan_review",
        "--manifest",
        str(e.release.header("page")),
        "--sha256",
        weight,
        "--device",
        "cuda",
        "--page",
        str(s.W / "png-jpg" / row["source"]),
        "--questions",
        str(dest / "questions.json"),
        "--out",
        str(out),
    ]
    tic = perf_counter()
    invocation = subprocess.run(
        command, check=True, stdout=subprocess.PIPE, timeout=180
    )
    duration = perf_counter() - tic
    result = json.loads(invocation.stdout)
    new = c.sha(out / "result.json")
    fresh = seal.recover(out, source, question, weight, new)
    old_dir = e.REPORTS / str(row["ordinal"])
    old = c.read(old_dir / "result.json", seal_record["report"])
    new_report = c.read(out / "result.json", new)
    assert result["questions"] == 1
    assert result["marks"] == new_report["length"]
    assert result["stops"] == [fresh["stop"]]

    def no_confidence(a):
        return {k: v for k, v in a.items() if k != "probability"}

    return dict(
        ordinal=row["ordinal"],
        dataset=row["dataset"],
        cold_seconds=duration,
        complete=fresh["complete"],
        fresh=new,
        parent=seal_record["report"],
        bytes=e.usage(out),
        replays=dict(
            header=all(row.get(key) == value for key, value in fresh.items()),
            answer=no_confidence(old["answers"][0])
            == no_confidence(new_report["answers"][0]),
            page=old["page"] == new_report["page"],
            files=old["files"] == new_report["files"],
            trace=new == seal_record["report"],
        ),
    )


def photos(samples):
    shots = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-dev-shm-usage"]
        )
        try:
            for role, j in samples.items():
                for w, h in [(1280, 900), (390, 844)]:
                    scene = browser.new_page(viewport=dict(width=w, height=h))
                    scene.context.set_offline(True)
                    path = e.REPORTS / str(j) / "index.html"
                    scene.goto(path.resolve().as_uri())
                    assert scene.locator("section h2").count() == 1
                    ok = scene.evaluate("""() => Array.from(document.images).every(v=>v.complete && v.naturalWidth>0) &&
                     document.documentElement.scrollWidth<=window.innerWidth+1""")
                    if not ok:
                        raise ValueError("Unreadable offline page", j, w)
                    dest = WORK / f"{role}-{w}.png"
                    scene.screenshot(path=str(dest), full_page=True)
                    shots.append(dict(role=role, ordinal=j, width=w, file=c.sha(dest)))
                    scene.close()
        finally:
            browser.close()
    return shots


def main(pin):
    os.umask(0o077)
    _, t = cap.setup((OUT, WORK), cpu=False)
    rows, cases = stored(pin)
    report = c.read(e.OUT, c.read(seal.OUT, pin)["source"])
    ledger = list(c.consume(e.LEDGER, report["rows"]))
    roster, samples = first(cases, rows)
    _, questions = e.addresses()
    with e.job(0.73) as worker:
        assert worker.world == 1
        measured = [
            run_one(
                r,
                ledger[r["ordinal"]],
                report["bindings"]["model"],
                questions[r["index"]],
            )
            for r in roster
        ]
        screenshots = photos(samples)
        total = report["bytes"] + sum(
            f.stat().st_size for f in WORK.rglob("*") if f.is_file()
        )
        cost = cap.device_cost(t, 2700)
    assert total < e.LIMIT and cost["cgroup_peak"] <= 16 << 30
    passed = all(
        all(item["replays"][k] for k in ("header", "answer", "page", "files"))
        for item in measured
    )
    print(
        "cli",
        passed,
        c.save(
            OUT,
            dict(
                verified=pin,
                code=c.sha(__file__),
                runs=measured,
                screens=screenshots,
                matched=passed,
                private_bytes=total,
                cost=cost,
                complete=True,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
