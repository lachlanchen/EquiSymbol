"""Freeze ninety-six independent free visual responses before any scoring."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
import sys

from playwright.sync_api import sync_playwright
import torch

from radial import build_study
from radial.ilm.tokens import vocabulary
from research.glyph_law.inputs import bounds, receipt
from research.glyph_law.student.browser.reader import verify
from research.stream_exam_kit import save_rows
from research.stream_legend import read, write, sha
from .. import compile as assets, emit as first
from ..complete import replay
from ..roster import SOURCES, RESERVE
from .connection import launch, open_page, inspect_requests

HERE = assets.DIR / "desk"
PUBLIC = assets.PUBLIC / "desk"
LOCAL = assets.LOCAL / "desk"
REQUEST = HERE / "panel.js"
RAW = LOCAL / "requests.jsonl.gz"
FREEZE = PUBLIC / "freeze.json"
STANDALONE = LOCAL / "offline.html"
WEB = LOCAL / "study.html"
PACKAGE = LOCAL / "package.json"
RULE = PUBLIC / "interchange.md"
GOAL = "bfa50348f33b81a6ac6b7303b1548a9267ec3616db84560b130148f8ac0767be"
INITIAL = "d4b1a38e5d7a6318db6cccc0a56fb9d3453e316f4bc1006a2e7795eb75e806c3"
COMPLETE = "64adb67d0fffef0ff26ee81c055b258c040b0a467ba9785d5aaced329176710e"
PREVIOUS = "03950b2aa5a6dfe90bff4b63c360e6384f6032694128ff86add14ee5347d1ee9"
SUPPLEMENT = "d038175cc6d578630af73f17847b4a48e636ea029569cc0c6ba9ab64c1f14b6f"
DECISION = verify.collect.ENGINE.PUBLIC / "decision.json"
MODES = ("question", "page", "rotated")


def controls(result):
    """Require successful recording of both browser models, regardless of quality."""
    assert sha(verify.REPORT) == result and sha(RULE) == GOAL
    record = read(verify.REPORT)
    prior = verify.prerequisites(
        record["base"], record["drafts"], record["layout_freeze"], record["layout_result"]
    )
    layout, pen, allowed = prior
    assert sha(DECISION) == layout["decision"] and layout["training"] == record["model"]
    assert read(DECISION)["training"]["guided"]["sha256"] == record["model"]
    assert record["package"]["writer"] == pen["model"]
    assert record["prerequisites"] == allowed
    assert record["accepted"] == verify.passes(record["total"], record["layouts"], allowed)
    assert sha(verify.BROWSER) == record["package"]["html_sha256"]
    assert all(sha(p) == s for p, s in record["software"].items())
    assert sha(first.FREEZE) == INITIAL and sha(replay.FREEZE) == COMPLETE
    assert sha(assets.PUBLIC / "result.json") == PREVIOUS
    assert sha(replay.PUBLIC / "result.json") == SUPPLEMENT
    previous = read(replay.FREEZE)
    assert previous["bindings"] == replay.bindings()
    assert previous["outputs"] == sha(replay.RAW)
    spec, rows, panel = first.load_earlier_freeze(INITIAL)
    assert spec["panel"] == previous["panel"] == first.panel_digest(panel)
    chosen = {x["id"]: x for x in rows}
    cases = []
    for language in ("en", "zh"):
        for uid in panel[language]:
            src = chosen[uid]
            assert src["lang"] == language
            cases.append(dict(id=uid, lang=language, question=src["question"]))
    assert len({r["id"] for r in cases}) == 32
    return record, layout, cases, spec["panel"]


def bindings():
    files = [
        HERE / "connection.py",
        HERE / "collect.py",
        REQUEST,
        RULE,
        assets.ATLAS,
        RESERVE,
        SOURCES,
        first.FREEZE,
        replay.FREEZE,
        verify.REPORT,
        verify.BROWSER,
        DECISION,
        Path("models/glyph-stream/bytes.json"),
        Path("radial/ilm/tokens.py"),
        Path("radial/stream_codec.py"),
        Path("research/stream_exam_kit.py"),
    ]
    return {str(p): sha(p) for p in files}


def package(signature):
    web, offline, config = build_study.build(verify.BROWSER, signature)
    assert not config["provenance"]["fixture"]
    for file, content in ((STANDALONE, offline), (WEB, web)):
        file.parent.mkdir(parents=True, exist_ok=True)
        if not file.exists():
            file.write_bytes(content)
        assert sha(file) == build_study.digest(content)
    if not PACKAGE.exists():
        write(PACKAGE, config)
    assert read(PACKAGE) == config
    return config


def contents(text):
    v = vocabulary()
    table = {key[0]: i for i, key in enumerate(v.vocabulary) if len(key) == 1}
    pieces = v.encode(text)
    ids = [table[b] for b in text.encode()]
    assert len(table) == 256 and v.decode(ids) == v.decode(pieces) == text
    return [text, ids, pieces]


def make(a, cases):
    code = REQUEST.read_text().strip().removesuffix(";")
    for k, item in enumerate(cases):
        r = a.evaluate(code, contents(item["question"]))
        assert tuple(r["runs"]) == MODES and len(r["atlas"]) == 2
        for value in r["runs"].values():
            assert value["stop"] in {"eos", "width", "limit"}
            assert len(value["events"]) <= 192 and len(value["ledger"]) == value["size"]
        yield dict(id=item["id"], lang=item["lang"], **r)
        if (k + 1) % 4 == 0:
            print("recorded", k + 1, flush=True)


def main(result):
    t = perf_counter()
    torch.set_num_threads(1)
    budget = bounds(8, False)
    if RAW.exists() or FREEZE.exists():
        raise FileExistsError("An output archive exists")
    record, layout, cases, panel = controls(result)
    code = bindings()
    packed = package(record["package"]["html_sha256"])
    assert packed["provenance"]["checkpoint"] == layout["model"]
    with sync_playwright() as p:
        browser = launch(p)
        try:
            version = browser.version
            url = STANDALONE.resolve().as_uri()
            a, errors, traffic = open_page(browser, url, offline=True)
            a.wait_for_selector("body[data-ready=true]", state="attached")
            assert not a.locator("#status").text_content()
            assert (
                a.evaluate("async()=> (await EquiSymbolStudy.open()).meta.checkpoint") == layout["model"]
            )
            start = perf_counter()
            output = save_rows(RAW, make(a, cases))
            wall = perf_counter() - start
            assert not errors, errors[:1]
            inspect_requests(traffic, url)
        finally:
            browser.close()
    assert bindings() == code and all(sha(k) == v for k, v in packed["code"].items())
    assert controls(result) == (record, layout, cases, panel) and sha(RAW) == output
    cost = receipt(budget, t)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    write(
        FREEZE,
        dict(
            protocol=GOAL,
            bindings=code,
            package=packed,
            layout=result,
            training=record["model"],
            model=layout["model"],
            decision=layout["decision"],
            panel=panel,
            earlier=PREVIOUS,
            complete=SUPPLEMENT,
            network=0,
            browser=version,
            arms=MODES,
            requests=32,
            replies=96,
            cap=192,
            seconds=wall,
            outputs=output,
            cost=cost,
        ),
    )
    print("sealed", sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
