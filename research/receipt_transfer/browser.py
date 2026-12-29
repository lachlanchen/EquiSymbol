"""Evaluate the installed workspace with full receipt bytes and actual HTTP replies."""

from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import json
import subprocess
import sys

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from radial.stream_folio import Folio
from equisymbol.language import see
from equisymbol.document_eye import placed, runtime
from equisymbol.visual_dialogue import print_run, reading, layout
from research.reading_conversation import browser as ui
from research.reading_paper.browser import server
import ilm_client
from . import study as s, contract as l, emit, seal, grade
from .study import c

PLAN = "d418df6606c6b0e33b905b74cb2611b42a83138de6427bb2d716e1a9bed177a6"
EXAMPLE = Path.home() / ".cache/equisymbol/counter-check/lawson.jpg"
JPEG = "9bf5e29254a26e7d838831cf220cbc49875b4806ad32005bb5932a6dbe7072b2"
ROOT = Path("equisymbol/document_eye")


def physical(reply, photo):
    r = reply.record
    assert (
        r["source"]["size"] == list(photo.size) and s.rgb(photo) == r["source"]["rgb"]
    )
    assert (
        r["mode"] == "receipt"
        and r["reader"] == "outside"
        and r["weights"] == emit.api.PAST
    )
    tape = []
    answers = crops = 0
    for f in r["fields"]:
        if f["answer"]:
            data = reply.files[f["answer"]]
            expect = (
                reading.lexicon()
                .alphabet.spelling.render(f["value"].encode())
                .strip_labels()
            )
            runtime.verify(
                data,
                reply.files[f["name"] + ".png"],
                print_run.proof(expect)[1],
                expect,
            )
            answers += 1
            tape.extend(expect.cells)
        if f["witness"]:
            data = reply.files[f["witness"]]
            cut = photo.crop(tuple(f["box"])).convert("RGBA")
            x = reading.opaque(data)
            with Image.open(BytesIO(reply.files[f["name"] + "-source.png"])) as shown:
                assert (
                    len(x) == 1 and x.cells[0].original().size == cut.size == shown.size
                )
                assert (
                    x.cells[0].original().tobytes()
                    == cut.tobytes()
                    == shown.convert("RGBA").tobytes()
                )
            crops += 1
    if tape:
        f = Folio(tuple(tape))
        runtime.verify(reply.glyphs, reply.picture, print_run.proof(f)[1], f)
    return dict(answers=answers, crops=crops, marks=len(tape))


def core(r):
    fields = [
        {k: f[k] for k in ("name", "site", "answer", "witness", "value", "status")}
        for f in r["fields"]
    ]
    blobs = {
        f[k]: r["sha256"][f[k]] for f in fields for k in ("answer", "witness") if f[k]
    }
    return dict(
        fields=fields,
        boxes=r["site_boxes"],
        scores=r["scores"],
        paths=r["paths"],
        packets=blobs,
    )


def compare(native, actual):
    left = native["fields"]
    right = actual["fields"]
    compare = []
    for a, b in zip(left, right, strict=True):
        assert a["name"] == b["name"]

        def keys(field, record):
            return [record["packets"].get(field[k]) for k in ("answer", "witness")]

        def box(field, record):
            return record["boxes"][field["site"] - 1] if field["site"] else None

        same_box = box(a, native) == box(b, actual)
        same_data = keys(a, native) == keys(b, actual)
        compare.append(
            dict(
                field=a == b,
                box=same_box,
                ink=same_data,
                exact=a == b and same_box and same_data,
            )
        )
    delta = float(
        np.max(np.abs(np.array(actual["scores"]) - np.array(native["scores"])))
    )
    return dict(
        fields=compare,
        all=all(x["exact"] for x in compare),
        boxes=actual["boxes"] == native["boxes"],
        paths=actual["paths"] == native["paths"],
        max_delta=delta,
    )


def walk(api, lines, archive):
    outputs = []
    known = set()
    with ZipFile(archive, "x") as z:
        for j, ((meta, raw), released) in enumerate(
            zip(emit.inputs(), lines, strict=True)
        ):
            assert all(released[k] == v for k, v in meta.items())
            then = perf_counter()
            reply = api.receipt(raw)
            wall = perf_counter() - then
            assert not api.can_follow and reply.record["source"]["kind"] == "image"
            evidence = physical(reply, s.photo(raw))
            actual = core(reply.record)
            audit = compare(released["arms"]["outside"], actual)
            for name, blob in reply.files.items():
                if name.endswith(".eqg"):
                    addr = reply.record["sha256"][name]
                    if addr not in known:
                        z.writestr(ZipInfo(addr + ".eqg"), blob)
                        known.add(addr)
            outputs.append(
                dict(
                    **meta,
                    wire=wall,
                    server=reply.seconds,
                    core=actual,
                    sha=reply.record["sha256"],
                    audit=audit,
                    ink=evidence,
                    clock=reply.record["seconds"],
                )
            )
            if (j + 1) % 20 == 0:
                print(j + 1, sum(x["audit"]["all"] for x in outputs), flush=True)
    assert len(outputs) == 347
    return outputs, len(known)


def summarize(data, scored):
    totals = {}
    for fold in emit.FOLDS:
        part = [r for r in data if r["split"] == fold]
        g = [r["arms"]["outside"] for r in scored if r["split"] == fold]
        totals[fold] = dict(
            n=len(part),
            wire=grade.timings([r["wire"] for r in part]),
            server=grade.timings([r["server"] for r in part]),
            model=grade.timings([r["clock"]["read"] for r in part]),
            first_difference=next(
                (r["index"] for r in part if not r["audit"]["all"]), None
            ),
            max_delta=max(x["audit"]["max_delta"] for x in part),
            matched={
                k: sum(r["audit"][k] for r in part) for k in ("all", "boxes", "paths")
            },
            counts={
                k: sum(r["ink"][k] for r in part) for k in ("answers", "crops", "marks")
            },
            fields={
                k: sum(f[k] for r in part for f in r["audit"]["fields"])
                for k in ("field", "box", "ink", "exact")
            },
            scores={
                k: sum(x[k] for x in g)
                for k in g[0]
                if k not in ("fields", "seconds", "decode")
            },
        )
    return totals


def photograph(api, tmp):
    picture = c.check(EXAMPLE, JPEG).read_bytes()
    r = api.receipt(picture)
    photo = s.photo(picture)
    evidence = physical(r, photo)
    places = []
    for i, b in enumerate(r.record["site_boxes"]):
        if b[0] < b[2] and b[1] < b[3]:
            places.append(layout.Place(tuple(b), i, 1.0))
    assert places
    packed = placed.pack(see(layout.Page.take(photo, tuple(places))))
    reopened = api.receipt(packed)
    assert reopened.record["source"]["kind"] == "placed"
    assert (
        physical(reopened, photo) == evidence
        and r.record["sha256"] == reopened.record["sha256"]
    )
    assert core(reopened.record) == core(r.record)
    path = tmp / "lawson"
    proc = subprocess.run(
        [
            "tools/ilm-read",
            "--mode",
            "receipt",
            "--document",
            str(EXAMPLE),
            "--out",
            str(path),
        ],
        capture_output=True,
        timeout=120,
        check=False,
        text=True,
    )
    assert proc.returncode == 0 if r.complete else proc.returncode == 3
    original = c.read(path / "record.json")
    assert (
        core(original) == core(r.record)
        and json.loads(proc.stdout)["amounts"] == r.record["values"]
    )
    assert set(f.name for f in path.iterdir()) == set(r.files) | {"record.json"}
    assert all((path / name).read_bytes() == data for name, data in r.files.items())
    return dict(
        source=JPEG,
        eqp=c.digest(packed),
        positions=len(places),
        fields=r.record["fields"],
        stop=r.stop,
        measures=evidence,
        files=r.record["sha256"],
        code=proc.returncode,
    )


def screenshots(tmp, record):
    issues = []
    shots = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for tag, locale, width, height in [
                ("desktop", "en-US", 1380, 984),
                ("phone", "zh-CN", 398, 855),
            ]:
                tab = browser.new_page(
                    viewport=dict(width=width, height=height),
                    locale=locale,
                    accept_downloads=True,
                )
                tab.on("pageerror", lambda exc: issues.append(str(exc)))
                tab.on(
                    "request",
                    lambda req: None
                    if req.url.startswith((ui.ROOT, "blob:", "data:"))
                    else issues.append("external"),
                )
                assert tab.goto(ui.ROOT).ok
                tab.locator("#send:enabled").wait_for()
                tab.locator("#action").select_option("receipt")
                assert tab.locator("#words").is_hidden() and not tab.locator(
                    "#words"
                ).evaluate("e => e.required")
                tab.locator("#page").set_input_files(EXAMPLE)
                with tab.expect_response(
                    lambda res: res.url == ui.ROOT + "read", timeout=90000
                ) as data:
                    tab.locator("#send").click()
                answer = ilm_client._checked(data.value.json())
                assert answer.record["sha256"] == record["files"]
                tab.locator("article .money-row").last.wait_for()
                assert tab.locator("article .money-row").count() == 5
                assert (
                    tab.locator("article .money-row .amount").nth(2).inner_text()
                    == answer.record["values"]["total"]
                )
                tab.locator("article").evaluate("e=>e.scrollIntoView({block:'start'})")
                dest = tmp / (tag + ".png")
                ui.capture(tab, dest)
                tab.locator(".money-row .proof").first.click()
                tab.locator("#viewer:visible").wait_for()
                tab.locator("#close").click()
                with tab.expect_download() as dl:
                    tab.locator('article a[download="answer.eqg"]').click()
                assert dl.value.path().read_bytes() == answer.glyphs
                tab.locator("#action").select_option("extract")
                assert tab.locator("#words").is_visible()
                shots[tag] = c.sha(dest)
                tab.close()
        finally:
            browser.close()
    assert not issues, issues
    return shots


def run(pid, role, h):
    assert role in ("cpu", "hybrid")
    before = server(pid, role == "cpu")
    t, b = s.begin(
        role,
        c.check(s.A / "application.md", PLAN),
        s.path("check"),
        s.path("result"),
        s.R / "browser.py",
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "emit.py",
        "ilm_client.py",
        "tools/ilm",
        "tools/ilm-read",
        "research/reading_paper/browser.py",
        "research/reading_conversation/browser.py",
        *[
            ROOT / name
            for name in (
                "room.js",
                "room.css",
                "room.html",
                "room.py",
                "till.py",
                "placed.py",
                "desk.py",
            )
        ],
        *l.bindings(),
    )
    verify = l.read("check", h)
    d = l.read("result", verify["result"])
    assert verify["verified"]
    _, lines = seal.closed(d["seal"])
    api = ilm_client.Reader()
    assert api.capabilities()["receipt"]
    folder = s.W / ("workspace-" + role)
    if folder.exists():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=s.W) as temp:
        tmp = Path(temp)
        demo = photograph(api, tmp)
        pics = screenshots(tmp, demo)
        cases, parts = walk(api, lines, tmp / "strips.zip")
        scores = list(
            grade.grade(
                [
                    dict(
                        **{k: r[k] for k in ("split", "index", "source", "size")},
                        arms={
                            "outside": dict(
                                **r["core"],
                                seconds=r["server"],
                                decode_s=r["clock"]["decode"],
                            )
                        },
                    )
                    for r in cases
                ]
            )
        )
        groups = summarize(cases, scores)
        for fold, g in groups.items():
            print(fold, g["matched"], g["scores"]["exact"], g["server"], flush=True)
        logs = dict(
            strips=c.sha(tmp / "strips.zip"),
            records=c.rows(tmp / "answers.jsonl.gz", cases),
            scores=c.rows(tmp / "scores.jsonl.gz", scores),
        )
        for name, k in pics.items():
            src = tmp / (name + ".png")
            dst = s.A / role / src.name
            if dst.exists():
                c.check(dst, k)
            else:
                c.install(dst, lambda stream: stream.write(src.read_bytes()))
        tmp.rename(folder)
    after = server(pid, role == "cpu")
    s.finish(
        role,
        t,
        b,
        split=l.SPLIT,
        check=h,
        source=JPEG,
        example=demo,
        screenshots=pics,
        before=before,
        after=after,
        groups=groups,
        packets=parts,
        logs=logs,
        system="outside",
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
