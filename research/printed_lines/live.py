"""Exercise the installed /papers service in an ordinary browser, with the first CPU run as reference."""

from base64 import b64decode
from collections import Counter
from pathlib import Path
from time import perf_counter
import json
import sys
from zipfile import ZipFile, ZIP_STORED

from playwright.sync_api import sync_playwright
from equisymbol.document_eye.runtime import Envelope
from research.reading_paper.browser import server
from . import actual, delivery, study as s, whole
from .study import c

SITE = "http://127.0.0.1:8269"
RULE = "80f5ab219da0d952fbbcb64f393484b1893b7cc232bde42e7ab59b6824d01a7d"
PRIOR = "3bf26ce55e9a58f480750b6b266ebd7e245098e3709c2468de716ce8704fb996"
FRONT = Path("equisymbol/document_eye")


def unpack(obj):
    rec = obj["record"]
    files = {k: b64decode(v, validate=True) for k, v in obj["files"].items()}
    env = Envelope(rec, files)
    delivery.fixed(env)
    return env


def addresses(r):
    return [
        (d["page"], d["column"], d["rectangle"], d["field"], d["offset"])
        for d in r["hits"]
    ]


def parity(r, old):
    assert old is not None
    if "companion" in r:
        r = {k: v for k, v in r.items() if k != "companion"}
        r["hashes"] = {
            k: v for k, v in r["hashes"].items() if not k.startswith("writer-")
        }

    def value(a):
        x = a["reply"]
        return (
            x and x["source"],
            x and x["proposed"]["text"],
            x and x["original"]["eqg"],
            x and x["proposed"]["eqg"],
        )

    return dict(
        address=addresses(r) == addresses(old),
        decision=value(r) == value(old),
        answer=r["hashes"].get("answer.png") == old["hashes"].get("answer.png"),
        original=r["hashes"].get("original.png") == old["hashes"].get("original.png"),
        files=r["hashes"] == old["hashes"],
        record=delivery.canonical(r) == delivery.canonical(old),
    )


def query(tab, word, kind, source=None):
    if kind in ("typed", "ids"):
        tab.select_option("#qMode", "text" if kind == "typed" else "ids")
        value = (
            word
            if kind == "typed"
            else json.dumps(source.record["question"]["symbols"])
        )
        tab.fill("#query", value)
    else:
        assert kind in ("photo", "eqg")
        tab.select_option("#qMode", "file")
        code = kind == "eqg"
        tab.set_input_files(
            "#qFile",
            dict(
                name="question.eqg" if code else "question.png",
                buffer=source.files["question.eqg"] if code else whole.picture(word),
                mimeType="application/octet-stream" if code else "image/png",
            ),
        )


def send(tab, first, rank=1, compose=False):
    tick = perf_counter()
    if rank == 1 and tab.is_visible("#compose"):
        tab.set_checked("#compose", compose)
    url = SITE + ("/book" if first else "/read")
    with tab.expect_response(lambda res: res.url == url, timeout=420000) as posted:
        tab.click("#read" if rank == 1 else '[data-rank="' + str(rank) + '"]')
    assert posted.value.ok, posted.value.status
    data = posted.value.json()
    tab.locator("#read:enabled").wait_for()
    assert not tab.is_visible("#alert"), tab.locator("#alert").text_content()
    tab.wait_for_function(
        "Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0)"
    )
    sec = perf_counter() - tick
    assert data["reused"] == (not first)
    assert tab.locator(".result").count() == 5
    assert (
        tab.evaluate(
            "Math.max(document.body.scrollWidth,document.documentElement.scrollWidth)-window.innerWidth"
        )
        <= 1
    )
    env = unpack(data)
    rec = env.record
    assert ("companion" in rec) == compose
    if rec["reply"]:
        assert rec["reply"]["rank"] == rank
        assert (
            tab.locator(".answer:not(.alt) p").first.text_content()
            == rec["reply"]["proposed"]["text"]
        )
    if compose:
        assert tab.locator(".answer.alt").count() == 1
    return env, dict(elapsed=sec, **data["processing"])


def check_download(tab, env, name):
    link = tab.locator('[download="' + name + '"]')
    assert link.count() == 1
    if not link.is_visible():
        link.locator("xpath=ancestor::details[1]").locator("summary").first.click()
    with tab.expect_download() as action:
        link.click()
    assert action.value.path().read_bytes() == env.files[name]


def article(browser, number, source, folder, expected, store, write, role):
    doc, path = source
    narrow = (number + (role == "hybrid")) % 2
    tab = browser.new_page(
        viewport=dict(width=390, height=844)
        if narrow
        else dict(width=1440, height=980),
        locale="zh-CN" if narrow else "en-US",
        accept_downloads=True,
    )
    tab.set_default_timeout(80000)
    issues = []
    tab.on("pageerror", lambda e: issues.append(str(e)))
    assert tab.goto(SITE + "/papers").ok
    tab.locator("#read:enabled").wait_for()
    tab.select_option("#srcMode", "file")
    tab.set_input_files("#paper", str(path.resolve()))
    assert not tab.input_value("#first") and not tab.input_value("#last")
    images = {}
    metrics = Counter()
    timings = []
    rows = []
    extras = []
    key = doc["digest"]
    for i, word in enumerate(doc["prompts"]):
        for kind in ("typed", "photo"):
            query(tab, word, kind)
            use_writer = write and kind == "typed"
            env, cost = send(tab, not (i or kind == "photo"), compose=use_writer)
            r = env.record
            if not i:
                meta = r["document"]
                assert meta["pages"] == doc["pages"]
            timings.append(dict(kind=kind, **cost))
            old = expected[key, i, kind]["record"]
            same = parity(r, old)
            metrics.update(same)
            metrics["complete"] += int(bool(r["reply"]))
            addr = (
                c.digest(word) if kind == "typed" else store.keep(whole.picture(word))
            )
            rows.append(
                dict(
                    source=key,
                    index=i,
                    kind=kind,
                    question=addr,
                    seconds=cost["elapsed"],
                    record=store.add(env),
                    error=None,
                )
            )
            if i == 0 and kind == "typed":
                for name in (
                    ["answer.eqg", "writer-written.eqg"] if write else ["answer.eqg"]
                ):
                    check_download(tab, env, name)
                for k in ("eqg", "ids", "second"):
                    if k != "second":
                        query(tab, word, k, env)
                    extra, t = send(tab, False, rank=2 if k == "second" else 1)
                    v = extra.record
                    assert (v["question"]["eqg"], addresses(v)) == (
                        r["question"]["eqg"],
                        addresses(r),
                    )
                    if k != "second":
                        assert parity(v, r)["decision"]
                    extras.append(
                        dict(
                            case=k,
                            timing=t,
                            hash=delivery.fixed(extra),
                            rank=(v["reply"] or {}).get("rank"),
                        )
                    )
                assert extras[-1]["rank"] == 2
            if (i, kind) in [(0, "photo"), (2, "typed")]:
                title = f"document-{number}-{kind}.png"
                tab.screenshot(path=folder / title)
                images[title] = c.sha(folder / title)
                tab.click("#lang")
        print(role, number, i + 1, round(timings[-1]["elapsed"], 3), flush=True)
    with tab.expect_response(SITE + "/forget") as req:
        tab.click("#clear")
    assert req.value.ok
    tab.locator("#read:enabled").wait_for()
    assert (
        not tab.input_value("#paper")
        and not tab.input_value("#query")
        and not tab.is_visible("#output")
    )
    assert not issues, issues
    tab.close()
    return dict(
        sha=key,
        pages=doc["pages"],
        regions=meta["fields"],
        phone=bool(narrow),
        parity=dict(metrics),
        timings=timings,
        images=images,
        extras=extras,
    ), rows


def files(stage):
    return stage + ".zip", stage + ".jsonl.gz"


def start(pid, role, writer=False, check=None):
    assert role in ("cpu", "hybrid") and (not writer or role == "hybrid")
    stage = "desk-" + role
    t, b = s.begin(
        stage,
        *delivery.release(),
        s.R / "live.py",
        s.R / "actual.py",
        s.R / "whole.py",
        "research/reading_paper/browser.py",
        c.check(s.path("whole"), PRIOR),
        c.check(s.A / "browser.md", RULE),
        c.check(whole.FONT, whole.FONT_HASH),
        *(
            FRONT / f
            for f in (
                "room.py",
                "page_search.py",
                "desk.py",
                "papers.js",
                "papers.css",
                "papers.html",
            )
        ),
    )
    assert int(c.cost(t)["memory.max"]) <= 7 << 30
    if role == "hybrid":
        assert check
        path = c.BASE / "article-answers/check.json"
        b.update(c.pins([c.check(path, check), FRONT / "excerpts.py"]))
        gate = c.read(path, check)
        assert gate["verified"] and bool(gate["decision"]["application"]) == writer
    setup = server(pid, role == "cpu")
    group = list(whole.original())
    b.update(c.pins(whole.SOURCES))
    baseline = s.read("whole", PRIOR)
    original = actual.close(baseline, whole.MATERIAL, whole.LEDGER, group, False)
    expected = {(v["source"], v["index"], v["kind"]): v for v in original}
    archive, log = files(stage)
    folder = s.W / (stage + "-views")
    folder.mkdir(mode=0o700, exist_ok=True)
    rows = []
    docs = []
    with ZipFile(
        s.W / archive, "x", compression=ZIP_STORED
    ) as z, sync_playwright() as pw:
        store = whole.Repository(z)
        engine = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-background-networking",
                "--disable-gpu",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for j, src in enumerate(group):
                info, items = article(
                    engine, j, src, folder, expected, store, writer, role
                )
                docs.append(info)
                rows.extend(items)
        finally:
            engine.close()
    assert len(rows) == 48 and sum(doc["pages"] for doc in docs) == 117
    tally = sum([Counter(doc["parity"]) for doc in docs], Counter())
    assert (tally["decision"], tally["answer"], tally["address"]) == (
        48,
        48,
        48,
    ) or role == "hybrid"
    receipts = {archive: c.sha(s.W / archive), log: c.rows(s.W / log, rows)}
    s.finish(
        stage,
        t,
        b,
        files=receipts,
        documents=docs,
        blobs=len(store.seen),
        bytes=store.size,
        writer=writer,
        service_start=setup,
        service_end=server(pid, role == "cpu"),
        totals=tally,
        observations=48,
        auxiliary=9,
        companion=check,
    )


def verify(role, pin):
    assert role in ("cpu", "hybrid")
    phase = "desk-" + role
    stage = "verify-" + phase
    t, b = s.begin(
        stage,
        s.R / "live.py",
        s.R / "actual.py",
        s.R / "whole.py",
        s.R / "delivery.py",
        c.check(s.path(phase), pin),
        c.check(s.path("whole"), PRIOR),
        c.check(s.A / "browser.md", RULE),
    )
    rec = s.read(phase, pin)
    group = list(whole.original())
    for doc in rec["documents"]:
        for name, digest in doc["images"].items():
            c.check(s.W / (phase + "-views") / name, digest)
    original = actual.close(
        s.read("whole", PRIOR), whole.MATERIAL, whole.LEDGER, group, False
    )
    archive, log = files(phase)
    observed = actual.close(rec, archive, log, group, False)
    tally = Counter()
    companion = 0
    with ZipFile(s.file(rec, archive)) as z:
        for a, m in zip(original, observed, strict=True):
            for key in ("source", "index", "kind", "question"):
                assert m[key] == a[key]
            r = m["record"]
            if r is None or a["record"] is None:
                raise ValueError("Missing result")
            tally.update(parity(r, a["record"]))
            tally["complete"] += int(bool(r["reply"]))
            if rec["writer"] and m["kind"] == "typed":
                from equisymbol.document_eye import conversation

                conversation.replay(
                    r["companion"],
                    {
                        k.removeprefix("writer-"): z.read(h)
                        for k, h in r["hashes"].items()
                        if k.startswith("writer-")
                    },
                )
                companion += 1
            else:
                assert "companion" not in r
    assert tally == Counter(rec["totals"]) and companion == 24 * rec["writer"]
    q = c.read(s.path("questions"), delivery.QUESTION)
    path = s.W / "pilot-key.json"
    keys = c.read(path, q["key_sha256"])
    b.update(c.pins([path, s.path("questions")]))
    assert len(keys) == 3
    rows = {(v["source"], v["index"], v["kind"]): v for v in observed}
    scores = {}
    for arm in ["typed", "photo"] + (["companion"] if rec["writer"] else []):
        ext = arm == "companion"
        tag = "typed" if ext else arm
        values = actual.credit(rec, tag, range(3), rows, group, keys, ext)
        split = [
            actual.credit(rec, tag, [j], rows, group, keys, ext)["counts"]
            for j in range(3)
        ]
        assert values["counts"] == sum(split, Counter())
        scores[arm] = {**values, "by_paper": split}
    s.finish(
        stage,
        t,
        b,
        source=pin,
        scores=scores,
        parity=tally,
        full_reply_checks=companion,
        verified=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(*sys.argv[2:])
    else:
        pid, role, *aux = sys.argv[1:]
        if role == "hybrid":
            assert len(aux) == 2 and aux[0] in ("yes", "no")
            start(pid, role, aux[0] == "yes", aux[1])
        else:
            assert not aux
            start(pid, role)
