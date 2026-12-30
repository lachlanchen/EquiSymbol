"""Reopen the pictured conversations through the packaged server, without references."""

from collections import Counter
import gzip
import json
import sys
from time import perf_counter
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

import ilm_client as client
from equisymbol import story_camera
from research.passage_application import live
from research.reading_conversation import browser
from research.turn_memory import desk
from . import study as s, reserve, emit
from .study import c

PLAN = "1acc026b4a016a8e8a8fff4578adefce0b4ec7dbc30dd1da2a05158b53a4f420"
TEST = "41ee1a800212c7a47d13d3c67c262f64e1ef24e861262739617b031dce351d74"
EXAMPLES = s.A.parent / "writing-application"
RECORDS = "api.jsonl.gz"


def examine(reply, page, q):
    rec = reply.record
    r = rec["reading"]
    assert (
        rec["mode"] == "study"
        and r["network"] == "motion"
        and r["reader"] == story_camera.CHECK
    )
    assert rec["number"] == r["number"] and rec["follow"] == (r["number"] > 1)
    files = reply.files
    proof = r["evidence"]
    p = rec["page"]
    view = r["view"] or p
    assert r["page"] == p["packet"] and r["page_marks"] == p["marks"] == view["marks"]
    assert p["packet"] == c.digest(files["page.eqg"])
    assert view["packet"] == c.digest(
        files["view.eqg"] if r["view"] else files["page.eqg"]
    )
    assert (r["action"] == "quote") == bool(proof)
    for key in ("answer", "source", "question"):
        assert r[key]["packet"] == c.digest(files[key + ".eqg"])
        assert r[key]["png"] == c.digest(files[key + ".png"])
    if isinstance(page, bytes):
        assert live.identify(page, p, files["page.eqg"])
    if isinstance(q, bytes):
        capture = r["capture"]
        assert live.identify(q, capture, files["query-capture.eqg"])
        qid = live.digest_boxes(capture["boxes"])
    else:
        assert r["capture"] is None
        qid = None
    if proof:
        start, end = proof["start"], proof["stop"]
        assert proof["boxes"] == p["boxes"][start:end]
        left = proof["boxes"]
    else:
        assert (
            r["action"] == "learned" and r["answer"]["packet"] == r["source"]["packet"]
        )
        start = end = left = None
    return dict(
        stop="complete",
        turn=r["turn"],
        previous=r["previous"],
        page=view["packet"],
        cuts=live.digest_boxes(p["boxes"]),
        query_cuts=qid,
        question=r["question"]["packet"],
        answer=r["answer"]["packet"],
        original=r["source"]["packet"],
        image=r["answer"]["png"],
        original_image=r["source"]["png"],
        start=start,
        end=end,
        boxes=left,
    )


def archived(e):
    if e["stop"] == "unavailable":
        assert e["message"] == "source/This block is too long"
        return {"stop": "unavailable"}
    return (
        {
            k: e[k]
            for k in (
                "stop",
                "turn",
                "previous",
                "cuts",
                "query_cuts",
                "start",
                "end",
                "boxes",
            )
        }
        | {k: e[k]["sha"] for k in ("page", "question", "answer", "original")}
        | dict(image=e["answer"]["image"], original_image=e["original"]["image"])
    )


def replay(api, doc):
    from itertools import zip_longest

    base = s.read("sources", doc["source"])
    source = reserve.roster(base)
    archive = (
        item
        for item in c.consume(s.W / emit.RECORD, doc["files"][emit.RECORD])
        if item["arm"] == "lines"
    )
    with ZipFile(s.file(base, reserve.ZIP)) as z:
        commands = reserve.inputs(source, z, "lines")
        for i, (row, item) in enumerate(zip_longest(commands, archive)):
            request, index, page, qs = row
            assert (
                index == i == item["index"]
                and c.digest(page) == item["picture"]
                and len(qs) == 4
            )
            active = False
            for turn, (q, e) in enumerate(zip(qs, item["events"], strict=True)):
                assert c.digest(q) == item["questions"][turn]
                t = perf_counter()
                try:
                    r = api.follow(q) if active else api.ask(q, page, mode="study")
                except client.ReadingError as exc:
                    if str(exc) != "Local reader: input":
                        raise
                    active = False
                    observed = {"stop": "unavailable"}
                else:
                    elapsed = perf_counter() - t
                    active = True
                    observed = examine(r, page, q)
                    assert r.record["number"] == turn + 1 or observed["turn"] == 1
                if not active:
                    elapsed = perf_counter() - t
                expected = archived(e)
                yield dict(
                    index=i,
                    turn=turn,
                    group=request["group"],
                    observed=observed,
                    expected=expected,
                    changed=sorted(
                        k
                        for k in expected.keys() | observed.keys()
                        if expected.get(k) != observed.get(k)
                    ),
                    elapsed=elapsed,
                )
            if i % 50 == 49:
                print(i + 1, flush=True)


def public():
    run = json.loads(c.check(EXAMPLES / "run.json", TEST).read_bytes())
    path = c.check(EXAMPLES / "calls.jsonl.gz", run["files"]["calls.jsonl.gz"])
    requests = json.loads(
        (EXAMPLES.parent / "passage-application/questions.json").read_bytes()
    )[0]["queries"]
    pairs = [
        row["record"]
        for row in map(json.loads, gzip.decompress(path.read_bytes()).splitlines())
        if row["view"] == "picture" and row["example"] in (0, 1)
    ]

    def read(arch, record, key):
        h = record["documents"][key]["input"]["png"]
        data = arch.read(h)
        assert c.digest(data) == h
        return data

    with ZipFile(c.check(EXAMPLES / "replies.zip", run["files"]["replies.zip"])) as z:
        paper = read(z, pairs[0], "page")
        assert paper == read(z, pairs[1], "page")
        return paper, [read(z, r, "question") for r in pairs], requests


def check_browser(api):
    paper, pictures, queries = public()
    out = {}
    errors = []
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
            ],
        )
        try:
            for mobile in (False, True):
                tab = app.new_page(
                    viewport=dict(width=390, height=844)
                    if mobile
                    else dict(width=1352, height=908),
                    locale="zh-CN" if mobile else "en-US",
                )
                tab.on("pageerror", lambda err: errors.append(type(err).__name__))
                tab.on(
                    "request",
                    lambda r: None
                    if r.url.startswith((browser.ROOT, "blob:", "data:"))
                    else errors.append("unexpected request"),
                )
                assert tab.goto(browser.ROOT).ok
                tab.locator("#send:enabled").wait_for()
                for mode, qs in [
                    ("pictured", pictures),
                    ("keyboard", [r[0] for r in queries]),
                ]:
                    expected = []
                    for i, q in enumerate(qs):
                        reply = (
                            api.ask(q, paper, mode="study") if i == 0 else api.follow(q)
                        )
                        expected.append(examine(reply, paper, q))
                    tab.locator("#reset").click()
                    if tab.locator("#action").input_value() != "study":
                        tab.locator("#tasklist [data-for=study]").click()
                    assert tab.locator("#action").input_value() == "study"
                    tab.locator("#page").set_input_files(
                        dict(name="page.png", mimeType="image/png", buffer=paper)
                    )
                    answers = []
                    for i, q in enumerate(qs):
                        if isinstance(q, str):
                            tab.locator("#words").fill(q)
                        else:
                            tab.locator("#qfile").set_input_files(
                                dict(name="q.png", mimeType="image/png", buffer=q)
                            )
                        value, assets = browser.click(tab, fresh=i == 0)
                        got = client._checked(value)
                        assert examine(got, paper, q) == expected[i]
                        assert got.record["number"] == i + 1 and got.record["reading"][
                            "previous"
                        ] == bool(i)
                        text = got.record["reading"]["answer"]["text"]
                        answers.append(
                            dict(
                                text=text,
                                exact=text == queries[i][1],
                                packet=expected[i]["answer"],
                            )
                        )
                    key = ("phone-" if mobile else "desktop-") + mode
                    path = s.A / (key + ".png")
                    tab.screenshot(path=str(path))
                    out[key] = dict(answers=answers, image=c.sha(path))
                tab.close()
        finally:
            app.close()
    assert not errors
    return out


def main(pid, pin):
    assert __debug__ and pin == story_camera.CHECK
    start = s.start(
        "live",
        s.R / "live.py",
        s.R / "reserve.py",
        s.R / "emit.py",
        "equisymbol/story_camera.py",
        "equisymbol/document_eye/standalone.py",
        "research/passage_application/live.py",
        c.check(s.A / "serving.md", PLAN),
        c.check(s.path("check"), pin),
        c.check(EXAMPLES / "run.json", TEST),
        EXAMPLES.parent / "passage-application/questions.json",
        *desk.FILES,
    )
    doc = story_camera.authenticated()
    limits = live.process(pid)
    assert limits["memory.max"] <= 16 << 30
    api = client.Reader()
    info = api.capabilities()
    assert info["study"] == "motion" and info["about"]["release"] == pin
    assert info["about"]["restore_peak_allocated"] < 23 << 30
    then = perf_counter()
    path = s.W / RECORDS
    saved = c.rows(path, replay(api, doc))
    data = list(c.consume(path, saved))
    elapsed = perf_counter() - then
    counts = Counter()
    for n, r in enumerate(data):
        assert (r["index"], r["turn"]) == divmod(n, 4)
        counts[r["observed"]["stop"]] += 1
        counts["changed"] += bool(r["changed"])
        counts.update("drift_" + k for k in r["changed"])
    assert len(data) == 2000
    assets = check_browser(api)
    s.finish(
        "live",
        start,
        release=pin,
        counts=dict(counts),
        files={RECORDS: saved},
        requests=len(data),
        wall_s=elapsed,
        first_s=data[0]["elapsed"],
        seconds=sum(v["elapsed"] for v in data),
        browser=assets,
        about=info["about"],
        server=live.process(pid),
        verified=True,
        qualifies=counts["changed"] == 0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
