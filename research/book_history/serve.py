"""Deployment parity on the locked questions. No reference keys or missed drawings."""

from base64 import b64decode
from collections import Counter
from io import BytesIO
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import sys
from zipfile import ZipFile

from PIL import Image
import cv2
import torch

from equisymbol.document_eye import book_plates, room, history, history_release
from . import study as h, emit, seal
from .study import c


PLAN = "07e3973656247b6a310043c62134ab8b19b3ad68f4985ae1eb57b2ff4c1e2e1c"


def open_original(pin):
    checked = h.read("recount", pin)
    report = h.read("result", checked["result"])
    record = h.read("emit", h.read("seal", report["seal"])["emit"])
    locked = h.read("review", record["review"])
    entries = list(c.consume(h.W / "test.gz", locked["files"]["test.gz"]))
    answers = list(c.consume(h.W / emit.LEDGER, record["files"][emit.LEDGER]))
    packets = c.read(h.file(record, "packets.json"))
    assert len(entries) == len(answers)
    return entries, answers, packets, record


def compare(actual, saved):
    assert actual["status"] == saved["status"]
    assert actual == {k: v for k, v in saved.items() if k != "packet"}


def check_one(out, packets, raw):
    data, objects = out
    assert set(objects) == set(data["sha256"])
    assert all(c.digest(blob) == data["sha256"][k] for k, blob in objects.items())
    with Image.open(BytesIO(objects["question.png"])) as im:
        assert history.ink.visual_hash(im) == data["request"]["rgb"]
    if data["citation"] is None:
        assert data["selection"]["status"] != "ready" and data["source"] is None
        assert set(objects) == {"question.png"}
        return {}
    citation = data["citation"]
    key = f'{citation["id"]}/{citation["number"]}'
    packet = packets[key]
    assert data["selection"]["answer"]["page"] == citation["number"]
    assert data["selection"]["answer"]["edition"] == citation["id"]
    assert data["boxes"] == packet["boxes"]
    assert set(objects) == set(packet["sha256"]) | {"question.png", "original.png"}
    prior = {name: raw.read(key + "/" + name) for name in packet["sha256"]}
    assert all(objects[k] == blob for k, blob in prior.items())
    with Image.open(BytesIO(objects["original.png"])) as pic:
        assert history.pages.identity(pic) == citation["rgb"]
        return seal.verify_page(prior, packet, data["source"], pic)


def headless(app, archive, questions, answers, packets, key):
    checks = Counter()
    issued = []
    for edition in h.BOOKS:
        for kind in ("direct", "pair"):
            i = next(
                i
                for i, q in enumerate(questions)
                if q["edition"] == edition
                and q["print"] == "standard"
                and q["kind"] == kind
            )
            query = questions[i]
            expected = answers[i]["responses"][key]
            channels = (
                emit.channels(query["text"])
                if kind == "direct"
                else [("text", query["text"])]
            )
            first = None
            for route, prompt in channels:
                for scope, tag in (("own", edition), ("both", None)):
                    a = app.fresh(prompt, mode="plates", selection={"edition": tag})
                    assert a["continuation"] is None
                    record = a["record"]
                    assert record["request"] == expected["question"]
                    match = record["selection"]
                    compare(match, expected["selections"][scope + "_all"])
                    package = history.runtime.Envelope(
                        record, {k: b64decode(v) for k, v in a["files"].items()}
                    )
                    check_one(package, packets, archive)
                    digest = c.digest(
                        json.dumps(
                            record, ensure_ascii=False, sort_keys=True, allow_nan=False
                        ).encode()
                    )
                    if route == "text":
                        if first is None:
                            first = {}
                        first[scope] = digest
                    assert first[scope] == digest
                    issued.append(
                        dict(
                            i=i,
                            route=route,
                            scope=scope,
                            record=digest,
                            status=match["status"],
                        )
                    )
                    checks[route] += 1
    return dict(channels=dict(checks), issued=issued)


def main(pin):
    stage = "deployment"
    start, bind = h.begin(
        stage,
        h.A / "delivery.md",
        h.path("recount"),
        h.path("emit"),
        h.R / "emit.py",
        h.R / "seal.py",
        h.R / "serve.py",
        h.S / "history_release.py",
        h.S / "book_plates.py",
        h.S / "history.py",
        h.S / "plate_index.py",
    )
    c.check(h.A / "delivery.md", PLAN)
    assert pin == history_release.RECOUNT
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    q, rows, packets, record = open_original(pin)
    t = perf_counter()
    desk = book_plates.Desk.load(pin, preview=history_release.PREVIEW)
    restore = perf_counter() - t
    key = desk.decision["model"]
    seen = set()
    choices = Counter()
    physical = Counter()
    locate_s = []
    render_s = []
    with ZipFile(h.file(record, emit.IMAGES)) as original:
        for i, (prompt, old) in enumerate(zip(q, rows, strict=True)):
            expected = old["responses"][key]
            assert i == old["i"] and prompt["edition"] == old["edition"]
            for scope, tag in (("own", prompt["edition"]), ("both", None)):
                t = perf_counter()
                view = desk.locate(emit.value(prompt), tag)
                locate_s.append(perf_counter() - t)
                assert view.request == expected["question"]
                match = expected["selections"][scope + "_all"]
                compare(view.selection, match)
                choices[scope + "_" + match["status"]] += 1
                if match["status"] != "ready":
                    assert desk.issue(view).files.keys() == {"question.png"}
                    continue
                if match["packet"] in seen:
                    continue
                t = perf_counter()
                result = desk.issue(view)
                render_s.append(perf_counter() - t)
                physical.update(check_one(result, packets, original))
                seen.add(match["packet"])
            if i % 120 == 119:
                print(i + 1, len(seen), flush=True)
        app = room.Workspace(SimpleNamespace(writer=None, about={}), plates=desk)
        cases = headless(app, original, q, rows, packets, key)
    bad = {k: v["original"] for k, v in desk.details.items()}
    bad[h.BOOKS[0]] = "0" * 64
    try:
        book_plates._documents(book_plates.books.personal(), bad)
    except ValueError as e:
        assert "changed source" in str(e)
    else:
        raise AssertionError("changed document admitted")
    assert sum(choices.values()) == 2 * len(q)
    h.publish(
        stage,
        start,
        bind,
        recount=pin,
        decision=desk.decision,
        comparisons=2 * len(q),
        questions=len(q),
        status=dict(choices),
        pages=len(seen),
        physical=dict(physical),
        restored_s=restore,
        median_lookup_s=median(locate_s),
        median_page_s=median(render_s) if render_s else None,
        changed_source_rejected=True,
        workspace=cases,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
