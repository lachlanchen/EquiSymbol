"""Exercise the same running application at both widths. No answers are supplied."""

from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Thread
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from equisymbol.following_ink import desk
from equisymbol.ink_translation import service
from equisymbol.paired_stream import PairedStrip
from research.ink_translation import browser as old, read, book
from research.open_reading import site
from radial.stream_folio import Glyph
from tools.read_glyphs import ENGINE
from . import study as s, emit, reserve, bank, fit
from .study import c

APPLICATION = "69e1ee99c69e712e6156e637049323a0fa8a14150b75cde99df0cbe4aa6d3751"
SUMMARY = "application-results.jsonl.gz"
INDEX = "candidate.json"
SIZE = 4
CHANGE = "The reading group meets at the Green Street Library every Thursday. On Friday the same group meets at the City Museum for a short tour."
Q1 = "读书会每周二在哪里见面？"
Q2 = "读书会周五在哪里见面？"


@contextmanager
def local(instance):
    with desk.Local(instance) as app:

        class Capture(app.RequestHandlerClass):
            def do_POST(self):
                old._wire.clear()
                return super().do_POST()

            def push(self, **data):
                old._wire.append(json.dumps(data, ensure_ascii=False, allow_nan=False))
                return super().push(**data)

        app.RequestHandlerClass = Capture
        owner = Thread(target=app.serve_forever, args=(0.15,))
        owner.start()
        try:
            yield app.url + "/"
        finally:
            app.shutdown()
            owner.join(10)
            assert not owner.is_alive()


def validate(pg, source, log):
    data = log["translation"]
    raw = PairedStrip.loads(b64decode(source["packet"]))
    photos = pg.locator(".origin .match img")
    sequence = data["provenance"]
    if not sequence:
        assert photos.count() == 0
        return
    pos = pg.locator("#trail button[aria-pressed=true]").evaluate(
        "x=>[...x.parentNode.children].indexOf(x)"
    )
    row = sequence[pos]
    candidates = sorted(row["source"], key=lambda point: -point[1])[:4]
    assert photos.count() == len(candidates)
    for i, (offset, _) in enumerate(candidates):
        location = photos.nth(i).get_attribute("src")
        with Image.open(BytesIO(b64decode(location.split(",")[1]))) as x:
            assert Glyph.from_image(x).digest == raw.original.cells[offset].digest
    assert len(sequence) == data["glyphs"]
    for i, v in enumerate(sequence):
        assert i == v["index"] and v["written"] == v["proposed"]
        portion = (1 - v["gate"]) * v["generator_probability"] / v["probability"]
        assert abs(portion + sum(x[1] for x in v["source"]) - 1) < 0.00003


def intervene(pg, answer, log, key, out):
    steps = log["translation"]["provenance"]
    first = next((i for i, z in enumerate(steps) if 18 <= z["written"] <= 27), 0)
    alt = "6" if steps[first]["written"] == 27 else "9"
    pg.locator("#trail button").nth(first).click()
    pg.locator("#swap").fill(alt)
    pg.locator("#rewrite").click()
    pg.locator("#undo").wait_for()
    edit = json.loads(old.pull(pg, "log"))
    assert edit["intervened_at"] == first
    assert edit["input_sha256"] == log["input_sha256"]
    reply = old.pull(pg, "save")
    initial = PairedStrip.loads(b64decode(answer["packet"]))
    changed = PairedStrip.loads(reply)
    assert initial.original.cells[:first] == changed.original.cells[:first]
    assert initial.reading.cells[:first] == changed.reading.cells[:first]
    assert changed.reading.cells[first] != initial.reading.cells[first]
    e = edit["translation"]["provenance"]
    assert steps[:first] == e[:first] and e[first]["prefix"] == steps[first]["prefix"]
    assert e[first]["written"] == ord(alt) - 30 and edit["translation"]["edited"] == 1
    positions = sum(
        i["written"] != j["written"] for i, j in zip(steps[first + 1 :], e[first + 1 :])
    ) + abs(len(steps) - len(e))
    after = e[first + 1 :] or [edit["translation"]["parts"][0]["end_action"]]
    before = steps[first + 1 :] or [log["translation"]["parts"][0]["end_action"]]
    probability = bool(
        after[0] and before[0] and after[0]["probability"] != before[0]["probability"]
    )
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    out[key + "-changed.eqr"] = reply
    out[key + "-edit.png"] = pg.screenshot(full_page=True)
    text = pg.locator("#outputText").text_content()
    pg.locator("#undo").click()
    assert old.pull(pg, "save") == b64decode(answer["packet"])
    assert json.loads(old.pull(pg, "log")) == log
    return dict(
        place=first,
        inserted=alt,
        text=text,
        prior=answer["text"],
        suffix_changes=positions,
        next_probability_changed=probability,
        old=answer["sha"],
        new=c.digest(reply),
    )


def examples(pg, kind, assets):
    observations = {}

    def store(tag, mode="translate"):
        trace, rep, z, wall = old.run(pg, mode)
        observations[tag] = old.describe((trace, rep), wall)
        if mode == "translate":
            validate(pg, z, trace)
            observations[tag]["backed"] = sum(
                w["source_share"] > 0.5 for w in trace["translation"]["provenance"]
            )
        return rep, z, trace

    old.clear(pg, "translate")
    pg.locator("#group").click()
    pg.locator("#pRemove").wait_for()
    rep, source, _ = store("picture")
    for name, v in [("source", source), ("translation", rep)]:
        assets[kind + "-" + name + ".eqr"] = b64decode(v["packet"])
    assets[kind + "-reply.png"] = b64decode(rep["marks"])
    assets[kind + "-writer.png"] = pg.screenshot(full_page=True)
    pg.locator("#reuse").click()
    for j, q in enumerate((Q1, Q2)):
        pg.locator("#q").fill(q)
        picked, again, _ = store("follow" + str(j + 1), "answer")
        assert again["packet"] == rep["packet"]
        assets[kind + "-follow" + str(j + 1) + ".eqr"] = b64decode(picked["packet"])
        if j == 0:
            assets[kind + "-quote.png"] = pg.screenshot(full_page=True)
    for name, target, raw, ext, expected in [
        ("reopen", "read", rep["packet"], "eqr", "picture"),
        ("reprint", "translate", source["packet"], "eqr", "picture"),
        ("glyphs", "translate", source["mark_stream"], "eqg", "picture"),
    ]:
        old.clear(pg, target)
        old.attach(pg, b64decode(raw), "saved." + ext)
        current, _, _ = store(name, target)
        assert current["sha"] == observations[expected]["sha"]
    assert source["ids"] is not None
    old.clear(pg, "translate")
    pg.locator("#pType").select_option("tokens")
    pg.locator("#p").fill(json.dumps(source["ids"]))
    restored, _, _ = store("tokens")
    assert restored["sha"] == rep["sha"]
    old.clear(pg, "translate")
    pg.locator("#p").fill(site.PRINTS["en"][0])
    store("typed")
    old.clear(pg, "translate")
    raw = site.r.print_page(CHANGE, "en")
    old.attach(pg, raw, "change.png")
    next_, _, _ = store("different_day")
    assets[kind + "-alternative.png"] = raw
    assets[kind + "-alternative.eqr"] = b64decode(next_["packet"])
    for lang, button in (("en", "group"), ("zh", "visit")):
        old.clear(pg, "answer")
        pg.locator("#" + button).click()
        pg.locator("#pRemove").wait_for()
        x, src, _ = store(lang, "answer")
        old.clear(pg, "answer")
        old.attach(pg, b64decode(src["packet"]), "source.eqr")
        old.attach(pg, site.r.print_page(old.reader.OTHER[lang], lang), "q.png", "q")
        store(lang + "_second", "answer")
    old.clear(pg, "read")
    ink = old.reader.custom()
    old.attach(pg, ink.eqr, "custom.eqr")
    u, _, _ = store("unnamed", "read")
    assert PairedStrip.loads(b64decode(u["packet"])) == ink
    for j, text in enumerate([*old.AUTHORED, old.PASSAGE]):
        old.clear(pg, "translate")
        pg.locator("#p").fill(text)
        v, _, trace = store("notice" + str(j))
        observations["notice" + str(j)]["prompt"] = text
        if j == 1:
            assets[kind + "-train.eqr"] = b64decode(v["packet"])
            assets[kind + "-train.png"] = pg.screenshot(full_page=True)
            observations["intervention"] = intervene(pg, v, trace, kind, assets)
    assert len(observations["notice8"]["stop"]) > 1
    old.clear(pg, "read")
    x = b64decode(rep["packet"])
    old.attach(pg, x[:-1] + bytes([x[-1] ^ 1]), "defect.eqr")
    pg.locator("#submit").click()
    pg.locator("#error").wait_for()
    assert not pg.locator("#ready").is_visible()
    old.clear(pg, "read")
    return observations


def observe(pg, doc):
    old_c = s.prior("inputs")
    photos = s.initial.read("photos", old_c["photos"])
    roster = s.initial.read("reservation", old_c["reservation"])
    camera = s.read("camera", doc["camera"])
    test = s.read("reservation", camera["reservation"])
    runs = list(s.rows(doc, emit.ANSWERS))
    prior = {
        (v["panel"], v["id"]): v
        for v in s.rows(doc, emit.ADDRESS)
        if v["view"] == "picture"
    }
    todo = [
        (a, s.initial.file(r, f), s.initial.rows(r, z))
        for a, r, f, z in read.offered(photos, roster)
    ]
    todo.append(
        (
            "document",
            s.file(test, reserve.PHOTOS),
            (r for r in s.rows(test, reserve.ROWS) if not r["section"]),
        )
    )
    stats = Counter()
    for panel, f, rows in todo:
        with ZipFile(f) as archive:
            for i, r in enumerate(rows):
                if i >= SIZE:
                    break
                im = archive.read(r["photo"] + ".png")
                assert c.digest(im) == r["photo"]
                earlier = prior[panel, r["id"] if panel == "document" else r["order"]]
                addr = earlier["location"]
                record = runs[addr]["answers"]["full"] if addr is not None else None
                old.clear(pg, "translate")
                old.attach(pg, im, "page.png")
                stats[panel] += 1
                if record is None:
                    pg.locator("#submit").click()
                    pg.wait_for_function(
                        "()=>!document.querySelector('#submit').disabled"
                    )
                    yield dict(
                        panel=panel,
                        photo=r["photo"],
                        unavailable=True,
                        attempted=not pg.locator("#error").is_visible(),
                    )
                    continue
                tr, v, src, elapsed = old.run(pg, "translate", allow_empty=True)
                validate(pg, src, tr)
                same = src["sha"] == earlier["packet"]
                matches = bool(
                    v
                    and v["sha"] == record["packet"]
                    and v["text"] == record["text"]
                    or not v
                    and not record["packet"]
                ) and [k["stop"] for k in tr["translation"]["parts"]] == [
                    record["stop"]
                ]
                yield dict(
                    panel=panel,
                    photo=r["photo"],
                    input=src["sha"],
                    reader=same,
                    answer=v["sha"] if v else None,
                    reply=matches,
                    unchanged=matches and same,
                    seconds=elapsed,
                    source=earlier["packet"],
                    previous=record["packet"],
                )
    assert set(stats.values()) == {SIZE} and len(stats) == 3


def spec(audit, digest, app):
    out = s.read("outputs", audit["outputs"])
    training = s.read("fit", out["fit"])
    book0 = s.prior("book")
    data = s.read("bank", training["bank"])
    table = book0["files"][book.FILE]
    item = dict(
        audit=digest,
        eligible=audit["decision"]["eligible"],
        verified=True,
        vocabulary=table,
        weights=training["files"][fit.WEIGHTS],
        bank=data["files"][bank.FILE],
        fit=out["fit"],
        parameters=training["params"]["trainable"],
    )
    if app == "original":
        item.update(camera=s.prior("inputs")["camera"], reader=app)
    else:
        from equisymbol.coherent_reading.installation import BROWSER, installed

        assert app == BROWSER
        item.update(camera=installed()[1]["sha"], reader="coherent", reader_browser=app)
    return item, out


def bindings(app):
    values = [
        c.check(s.A / "application.md", APPLICATION),
        s.R / "browser.py",
        *emit.BINDINGS,
        *(
            s.E / k
            for k in ("cli.py", "runtime.py", "desk.py", "inspect.js", "inspect.css")
        ),
        *(s.initial.E / k for k in ("cli.py", "desk.py", "runtime.py", "service.py")),
        *(s.initial.E / "ui" / k for k in ("index.html", *service.PUBLIC)),
        "tools/ilm-write",
        "tools/read_glyphs.py",
        *(f.relative_to(Path.cwd()) for f in ENGINE),
        s.earlier.R / "browser.py",
        s.earlier.R / "site.py",
        s.initial.R / "browser.py",
        s.initial.path("inputs"),
        s.initial.path("book"),
    ]
    if app != "original":
        from equisymbol.coherent_reading import installation as camera

        path = Path("equisymbol/coherent_reading")
        values.extend(
            [
                c.check(camera.RELEASE.relative_to(Path.cwd()) / "browser.json", app),
                *(
                    path / j
                    for j in (
                        "installation.py",
                        "restore.py",
                        "bundle.py",
                        "reader.py",
                        "join.js",
                    )
                ),
                "docs/read-page.html",
            ]
        )
    return values


def main(digest, app="original"):
    t, b = s.begin(
        "browser", c.check(s.path("audit"), digest), *bindings(app), gpu=True
    )
    torch.set_float32_matmul_precision("highest")
    audit = s.read("audit", digest)
    config, out = spec(audit, digest, app)
    index = s.W / INDEX
    encoded = (json.dumps(config, sort_keys=True, indent=2) + "\n").encode()
    if index.exists():
        assert index.read_bytes() == encoded
    else:
        c.install(index, lambda fp: fp.write(encoded))
    receipts = {INDEX: c.digest(encoded)}
    assets = {}
    obs = {}
    meter = s.earlier.energy.energy()
    tick = perf_counter()
    # The study already owns the exclusive GPU lock for the whole stage.
    from equisymbol.following_ink.runtime import Engine

    if app == "original":
        from tools.read_glyphs import Reader
    else:
        from equisymbol.coherent_reading.reader import Reader
    with Reader() as eye:
        assert (getattr(eye, "patch", None) or eye.model) == config["camera"]
        engine = Engine.load(index=index, device="cuda", trial=True)
        instance = desk.Desk(eye, engine)
        torch.cuda.synchronize()
        startup = perf_counter() - tick
        print("started", startup, flush=True)
        with local(instance) as url, sync_playwright() as player:
            browser = player.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-extensions",
                    "--disable-background-networking",
                ],
            )
            try:
                version = browser.version
                for k in ("desktop", "phone"):
                    phone = k == "phone"
                    ctx = browser.new_context(
                        viewport=dict(
                            width=390 if phone else 1430, height=844 if phone else 1000
                        ),
                        locale="zh-CN" if phone else "en-US",
                        has_touch=phone,
                        is_mobile=phone,
                        accept_downloads=True,
                    )
                    pg = ctx.new_page()
                    pg.set_default_timeout(70000)
                    errors = []
                    requests = []
                    pg.on("pageerror", lambda e: errors.append(str(e)))
                    pg.on("request", lambda r: requests.append(r.url))
                    pg.goto(url)
                    obs[k] = examples(pg, k, assets)
                    if not phone:
                        held = list(observe(pg, out))
                    assert not errors and all(u.startswith(url) for u in requests)
                    print(k, len(obs[k]), flush=True)
                    ctx.close()
            finally:
                browser.close()
    for k, row in obs["desktop"].items():
        if "sha" in row:
            assert row["sha"] == obs["phone"][k]["sha"]
    assert obs["desktop"]["intervention"] == obs["phone"]["intervention"]
    receipts[SUMMARY] = c.rows(s.W / SUMMARY, held)
    checked = {}
    for k, data in assets.items():
        p = s.A / "examples" / k
        if p.exists():
            assert p.read_bytes() == data
        else:
            c.install(p, lambda fp: fp.write(data))
        checked[k] = c.digest(data)
    counts = {
        k: {
            z: sum(bool(r.get(z)) for r in held if r["panel"] == k)
            for z in ("reader", "reply", "unchanged", "unavailable")
        }
        for k in ("typeset", "screen", "document")
    }
    print(counts, flush=True)
    s.finish(
        "browser",
        t,
        b,
        board=meter,
        audit=digest,
        files=receipts,
        spec=config,
        restore_s=startup,
        examples=obs,
        payload=checked,
        browser=version,
        check=counts,
        remote=0,
        per=SIZE,
        questions=[Q1, Q2],
        changed_prompt=CHANGE,
        passage=site.PRINTS["en"][0],
        eligible=config["eligible"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
