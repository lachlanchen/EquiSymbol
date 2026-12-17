"""Test what is portable between detector runs. Preserve the original mismatch."""

from __future__ import annotations

from collections import Counter
import os
import sys
from threading import Thread
from time import perf_counter

from equisymbol import study, read_articles as app
from research.glyph_law.inputs import bounds, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from . import browser, emit, grade

ORIGINAL = "bae60ef8c9a6eda4ce92201802fd1fc960fc35982833f2b0ea2d1d5276a82fd6"


def analyze(boxes, scans, answer, gpu):
    a, b = answer["start"], answer["end"]
    x, y = gpu["left"], gpu["right"]
    assert b - a == y - x and a >= 0 and x >= 0
    assert answer["locations"] == boxes[a:b] and gpu["boxes"] == scans[x:y]
    matches = [j for j, v in enumerate(boxes) if v == scans[x] and boxes[j : j + (y - x)] == scans[x:y]]
    current = Counter(tuple(t) for t in boxes)
    first = Counter(tuple(t) for t in scans)
    return dict(
        cpu_n=len(boxes),
        gpu_n=len(scans),
        cpu_only=sum((current - first).values()),
        gpu_only=sum((first - current).values()),
        offset=a - x,
        identical_interval_pixels=answer["locations"] == gpu["boxes"],
        matches=len(matches),
        unique_physical_address=matches == [a],
    )


class Recorder:
    def __init__(self, agent, cases, scans):
        self.agent = agent
        self.order = iter(cases.items())
        self.scans = scans
        self.metrics = {}

    def submit(self, request):
        actual = self.agent.submit(request)
        if request["op"] == "find" and "windows" in actual:
            name, (doc, _, _, _, gpu) = next(self.order)
            page = self.agent.state.page
            a, b = actual["start"], actual["end"]
            assert (
                page.slice(a, b, original=True).fingerprint
                == gpu["original"]
                == actual["streams"]["evidence"]["fingerprint"]
            )
            assert (
                page.slice(a, b).fingerprint
                == gpu["working"]
                == actual["streams"]["answer"]["fingerprint"]
            )
            if name == "glyph":
                assert (a, b) == (gpu["left"], gpu["right"]) and actual["locations"] == gpu["boxes"]
                self.metrics[name] = dict(at_original_indices=True)
            else:
                boxes = page.native.field.base.region(0, len(page))
                old = self.scans[doc["id"], name]
                self.metrics[name] = analyze(boxes, old["boxes"], actual, gpu)
        return actual


def main(*args):
    start = perf_counter()
    root = bounds(5, False)
    initial = app.ROOT / "browser.json"
    assert sha(initial) == ORIGINAL
    old = read(initial)
    assert old["passed"] is False and all(sha(k) == v for k, v in old["bindings"].items())
    out = app.ROOT / "physical-browser.json"
    folder = grade.r.HOME / "physical-browser"
    assert not out.exists() and not folder.exists()
    folder.mkdir(mode=0o700)
    cases = browser.cases()
    source = emit.frozen(read(grade.OUT)["bindings"]["freeze"])
    sought = {(v[0]["id"], k) for k, v in cases.items()}
    scans = {
        (x["id"], x["view"]): x["scan"]
        for x in load_rows(emit.FOLDER / "calls.gz", source["files"]["calls.gz"])
        if (x["id"], x["view"]) in sought
    }
    agent = app.workspace(study.parser().parse_args(args))
    recorder = Recorder(agent, cases, scans)
    try:
        with study.Desk(recorder) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                replay = browser.session(agent, server, cases, folder)
            finally:
                server.shutdown()
                worker.join()
    finally:
        agent.close()
    assert replay["controls"] == old["controls"]
    assert recorder.metrics.keys() == cases.keys()
    keys = ("view", "slot", "windows", "marks", "question", "stream", "beyond", "coordinates")
    for one, two in zip(old["long"], replay["long"], strict=True):
        assert all(one[k] == two[k] for k in keys)
    physical = all(
        x.get("unique_physical_address", x.get("at_original_indices")) for x in recorder.metrics.values()
    )
    write(
        out,
        dict(
            browser=ORIGINAL,
            code=sha(__file__),
            result=app.TEST,
            physical=physical,
            ordinal=old["passed"],
            details=recorder.metrics,
            repeat=replay,
            cost=receipt(root, start),
        ),
    )
    print("terminal", physical, sha(out), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
