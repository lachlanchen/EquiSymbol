"""Exercise the scored local browser on early and late inputs, preserving original pixels."""

from __future__ import annotations
import os
import sys
from pathlib import Path
from threading import Thread
from time import perf_counter
from zipfile import ZipFile

from playwright.sync_api import sync_playwright
from equisymbol import study, read_articles as app
from equisymbol.overlap_law import windows
from research.glyph_law.inputs import bounds, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.visual_study.browser import inspect
from . import emit, grade


def cases():
    assert sha(grade.OUT) == app.TEST
    book = read(grade.OUT)
    release = emit.frozen(book["bindings"]["freeze"])
    articles, photos, _ = emit.fresh.requests(release["bindings"]["inputs"], pixels=False)
    docs = {x["id"]: x for x in articles}
    prints = {x["id"]: x for x in photos}
    winners = {}
    for row in load_rows(grade.RESULTS, book["grades"]):
        if row["key"] != grade.FRESH:
            continue
        v = row["view"]
        for detail in row["questions"]:
            if detail["late"] and detail["scores"]["learned"]["exact"]:
                winners.setdefault(v, (row["id"], detail["slot"]))
    assert set(winners) == set(emit.p.VIEWS)
    led = load_rows(emit.FOLDER / "calls.gz", release["files"]["calls.gz"])
    outputs = {(x["id"], x["view"]): x for x in led if x["key"] == grade.FRESH}
    proofs = {}
    for v in emit.p.VIEWS:
        i, k = winners[v]
        d = docs[i]
        meta = prints[i]
        rebuilt, photos = emit.p.draw([d])
        assert rebuilt == [meta]
        obs = outputs[i, v]
        address = obs["queries"][k]["conditions"]["question"]["answers"]["learned"]
        assert address["left"] >= 960 - meta["lengths"][k]
        proofs[v] = (d, meta, photos, k, address)
    return proofs


def session(app_, server, base, output):
    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        version = browser.version
        tab = browser.new_page(viewport={"width": 1440, "height": 960}, accept_downloads=True)
        tab.set_default_timeout(55000)
        errors = []
        tab.on("pageerror", lambda x: errors.append(str(x)))
        tab.on(
            "request",
            lambda x: errors.append("external request")
            if not x.url.startswith((server.url + "/", "data:", "blob:"))
            else None,
        )

        def action(op, fn):
            with tab.expect_response(
                lambda r: r.url == server.url + "/page" and r.request.post_data_json["op"] == op
            ) as result:
                fn()
            response = result.value
            view = response.json()
            if not response.ok:
                raise ValueError(op, view.get("error"))
            if op != "model":
                if view["status"] != "ok":
                    raise ValueError(op, view["status"])
                tab.locator("body:not(.busy)").wait_for()
                assert not tab.is_visible("#error") and not errors
            return view

        header = action("model", lambda: tab.goto(server.url + "/study"))
        tab.wait_for_selector("#model.ready")
        assert header == app_.info
        source = action("load", lambda: tab.click("#example"))
        answer = action("find", lambda: tab.click("#submit"))
        original = app_.state.page.ask(inspect(answer["streams"]["question"], app_.joint).ink)
        assert (
            "windows" not in answer
            and original["visual"].fingerprint == answer["streams"]["answer"]["fingerprint"]
        )
        assert original["original"].fingerprint == answer["streams"]["evidence"]["fingerprint"]
        assert [answer[k] for k in ("start", "end", "locations")] == [
            original[k] for k in ("start", "end", "locations")
        ]
        short = dict(
            answer=original["visual"].fingerprint,
            evidence=original["original"].fingerprint,
            signs=source["streams"]["page"]["count"],
            unchanged=True,
        )
        with ZipFile(emit.FOLDER / "answers.zip") as previous:
            for view, (d, m, images, slot, expected) in base.items():
                tab.click("#open")
                kind = "text" if view == "glyph" else "image"
                tab.click(f'#sources button[data-type="{kind}"]')
                if kind == "text":
                    tab.fill("#paste", d["passage"])
                else:
                    tab.set_input_files(
                        "#file", dict(name="scan.png", mimeType="image/png", buffer=images[m[view]])
                    )
                loaded = action("load", lambda: tab.click("#import"))
                source_len = loaded["streams"]["page"]["count"]
                tab.fill("#query", d["questions"][slot])
                act = action("find", lambda: tab.click("#submit"))
                q_size = act["streams"]["question"]["count"]
                assert (
                    act["method"] == "learned"
                    and act["stop"] == "interval"
                    and q_size == m["lengths"][slot]
                )
                assert [list(x) for x in windows(source_len, q_size)] == act["windows"]
                assert len(act["windows"]) == len(act["probabilities"]) >= 2
                assert abs(sum(act["probabilities"]) - 1) < 1e-6
                assert "fields" in tab.inner_text("#resultStats") and tab.is_visible("#reply")
                raw = {}
                for new, old in (("answer", "working"), ("evidence", "original")):
                    stream = act["streams"][new]
                    true = inspect(stream, app_.joint).ink
                    raw[new] = true.fingerprint == expected[old] and true.framed() == previous.read(
                        expected[old] + ".png"
                    )
                snap = output / (view + ".png")
                tab.screenshot(path=snap, animations="disabled")
                results.append(
                    dict(
                        view=view,
                        slot=slot,
                        windows=len(act["windows"]),
                        marks=source_len,
                        question=q_size,
                        stream=raw,
                        beyond=act["start"] >= 960 - q_size,
                        coordinates=all(
                            act[k] == expected[t]
                            for k, t in (("start", "left"), ("end", "right"), ("locations", "boxes"))
                        ),
                        answer_seconds=act["seconds"],
                        screen=sha(snap),
                    )
                )
                print(
                    "original", view, raw, results[-1]["beyond"], results[-1]["coordinates"], flush=True
                )
        assert not errors
        browser.close()
    return dict(browser=version, controls=short, long=results, external_requests=0)


def main(*args):
    t = perf_counter()
    root = bounds(4, False)
    out = app.ROOT / "browser.json"
    private = grade.r.HOME / "browser"
    assert not out.exists() and not private.exists()
    base = cases()
    private.mkdir(mode=0o700)
    agent = app.workspace(study.parser().parse_args(args))
    try:
        with study.Desk(agent) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                result = session(agent, server, base, private)
            finally:
                server.shutdown()
                worker.join()
    finally:
        agent.close()
    admitted = all(
        x["coordinates"] and x["beyond"] and all(x["stream"].values()) for x in result["long"]
    )
    files = [
        Path(__file__),
        Path(study.__file__),
        Path(app.__file__),
        Path(app.article_scale.__file__),
        *study.UI.glob("*.*"),
    ]
    write(
        out,
        dict(
            bindings={str(k.resolve().relative_to(Path.cwd())): sha(k) for k in files},
            inclusion="first GPU exact region entirely beyond the first width by view in article order",
            decision=app.TEST,
            parameters=agent.info["parameters"],
            passed=admitted,
            **result,
            cost=receipt(root, t),
        ),
    )
    print("terminal", admitted, sha(out), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
