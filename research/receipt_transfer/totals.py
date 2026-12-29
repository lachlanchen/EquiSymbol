"""Evaluate the installed workspace with full receipt bytes and actual HTTP replies."""

from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import json
import subprocess
import sys

from PIL import Image
from playwright.sync_api import sync_playwright
from radial.stream_folio import Folio
from equisymbol.language import see
from equisymbol.document_eye import placed, runtime
from equisymbol.visual_dialogue import print_run, reading, layout
from research.reading_conversation import browser as ui
from equisymbol.document_eye import till
from .browser import core, compare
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
        r["mode"] == "receipt" and r["reader"] == "set" and r["weights"] == till.TOTAL
    )
    assert len(r["fields"]) == 1 and r["fields"][0]["name"] == "total"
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
                assert tab.locator("article .money-row").count() == 1
                assert (
                    tab.locator("article .money-row .amount").nth(0).inner_text()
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
                assert tab.locator("#action option").count() == 1
                shots[tag] = c.sha(dest)
                tab.close()
        finally:
            browser.close()
    assert not issues, issues
    return shots


def restrict(v):
    f = v["fields"][2]
    assert f["name"] == "total"
    return dict(
        fields=[f],
        boxes=v["boxes"],
        scores=[v["scores"][2]],
        paths=v["paths"],
        packets={i: v["packets"][i] for i in (f["witness"], f["answer"]) if i},
    )


def run(h):
    t, b = s.begin(
        "totals",
        s.path("check"),
        s.path("result"),
        s.R / "browser.py",
        s.R / "totals.py",
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "emit.py",
        "ilm_client.py",
        "tools/ilm-read",
        "equisymbol/receipt.py",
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
            )
        ],
        *l.bindings(),
    )
    verify = l.read("check", h)
    assert verify["verified"] and verify["decision"]["extra_total"]
    d = l.read("result", verify["result"])
    _, data = seal.closed(d["seal"])
    api = ilm_client.Reader()
    assert api.capabilities()["about"]["total_only"]
    folder = s.W / "total-review"
    if folder.exists():
        raise FileExistsError(folder)
    readings = []
    with TemporaryDirectory(dir=s.W) as stage:
        tmp = Path(stage)
        example = photograph(api, tmp)
        pics = screenshots(tmp, example)
        batch = tmp / "two"
        assert (
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "equisymbol.receipt",
                    "--total",
                    "--out",
                    str(batch),
                    str(EXAMPLE),
                    str(EXAMPLE),
                ],
                check=True,
                capture_output=True,
                timeout=120,
            ).returncode
            == 0
        )
        assert all(
            c.read(batch / i / "record.json")["sha256"] == example["files"]
            for i in ("000001", "000002")
        )
        seen = set()
        with ZipFile(tmp / "packets.zip", "x") as z:
            for j, ((meta, raw), ref) in enumerate(
                zip(emit.inputs(), data, strict=True)
            ):
                assert all(ref[k] == v for k, v in meta.items())
                start = perf_counter()
                a = api.receipt(raw)
                elapsed = perf_counter() - start
                assert not api.can_follow
                pix = physical(a, s.photo(raw))
                v = core(a.record)
                diff = compare(restrict(ref["arms"]["set"]), v)
                for name, blob in a.files.items():
                    if name.endswith(".eqg"):
                        key = a.record["sha256"][name]
                        if key not in seen:
                            z.writestr(ZipInfo(key + ".eqg"), blob)
                            seen.add(key)
                readings.append(
                    dict(
                        **meta,
                        wire=elapsed,
                        server=a.seconds,
                        core=v,
                        compare=diff,
                        sha=a.record["sha256"],
                        ink=pix,
                        clock=a.record["seconds"],
                    )
                )
                if not (j + 1) % 25:
                    print(j + 1, sum(r["compare"]["all"] for r in readings), flush=True)
        assert len(readings) == 347 and len(seen) > 0
        checks = []
        for r, (fold, idx, pin, group, gold) in zip(
            readings, grade.references(), strict=True
        ):
            assert (r["split"], r["index"], r["source"]) == (fold, idx, pin)
            k = r["core"]
            v = k["fields"][0]
            if group is None:
                mark = grade.prior.role(
                    v, gold["values"][2], gold["candidates"], k["boxes"]
                )
                ok = mark["exact"]
            else:
                ok = grade.vendor_score(v, k["boxes"], gold)["exact"]
            checks.append(dict(split=fold, index=idx, correct=bool(ok)))
        groups = {}
        for key in emit.FOLDS:
            rows = [r for r in readings if r["split"] == key]
            groups[key] = dict(
                n=len(rows),
                exact=sum(v["correct"] for v in checks if v["split"] == key),
                matched={
                    k: sum(r["compare"][k] for r in rows)
                    for k in ("all", "paths", "boxes")
                },
                max_score_difference=max(r["compare"]["max_delta"] for r in rows),
                distinct_spelling=sum(
                    r["core"]["fields"][0]["value"]
                    != u["arms"]["set"]["fields"][2]["value"]
                    for r, u in zip(readings, data, strict=True)
                    if r["split"] == key
                ),
                wire=grade.timings([r["wire"] for r in rows]),
                model=grade.timings([r["clock"]["read"] for r in rows]),
                counts={
                    k: sum(r["ink"][k] for r in rows)
                    for k in ("marks", "answers", "crops")
                },
            )
            print(key, groups[key])
        bits = dict(
            packets=c.sha(tmp / "packets.zip"),
            scores=c.rows(tmp / "scores.gz", checks),
            readings=c.rows(tmp / "answers.gz", readings),
        )
        for name, pin in pics.items():
            src = c.check(tmp / (name + ".png"), pin)
            dst = s.A / "totals" / src.name
            if dst.exists():
                c.check(dst, pin)
            else:
                c.install(dst, lambda f: f.write(src.read_bytes()))
        tmp.rename(folder)
    s.finish(
        "totals",
        t,
        b,
        split=l.SPLIT,
        check=h,
        example=example,
        screenshots=pics,
        groups=groups,
        packets=len(seen),
        logs=bits,
        reader="set",
        parity=all(v["compare"]["all"] for v in readings),
        batch=2,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
