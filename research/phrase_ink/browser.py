"""Check the installed camera and one real 4B writer at both browser widths."""

from base64 import b64decode
from collections import Counter
import json
from contextlib import contextmanager
import sys
from time import perf_counter
from zipfile import ZipFile

from playwright.sync_api import sync_playwright
import torch
from equisymbol.phrase_ink import desk, runtime
from equisymbol.coherent_reading import installation
from equisymbol.paired_stream import PairedStrip
from research.following_ink import browser as prior, reserve
from research.ink_translation import browser as old, read
from research.open_reading import site
from . import study as s, emit
from .study import c

APPLICATION = "ca84722d403ff8a7e1c650f7355e105311d922892e2c3f26d31770968324224b"
SUMMARY = "application-results.jsonl.gz"
SIZE, Q1, Q2, CHANGE = prior.SIZE, prior.Q1, prior.Q2, prior.CHANGE


@contextmanager
def local(instance):
    with desk.foreground(instance) as app:

        class Capture(app.RequestHandlerClass):
            def do_POST(self):
                old._wire.clear()
                return super().do_POST()

            def push(self, **data):
                old._wire.append(json.dumps(data, ensure_ascii=False, allow_nan=False))
                return super().push(**data)

        app.RequestHandlerClass = Capture
        yield app.url + "/"


def validate(pg, source, log):
    data = log["translation"]
    assert log["input_sha256"] == data["input_sha256"] == source["sha"]
    n = 0
    seen = []
    for row in data["runs"]:
        assert row["start"] == n and row["written"] == row["proposed"]
        n = row["end"]
        assert len(row["reading"]) == row["end"] - row["start"]
        assert row["choices"][0]["run"] == row["reading"]
        assert all(
            0 <= z["mass"] <= z["first"] + 1e-14 and z["first"] < 1 + 1e-10
            for z in row["choices"]
        )
        seen.append(len(row["reading"]))
    assert n == data["glyphs"]
    assert (
        pg.locator("#trail button").evaluate_all(
            "buttons=>buttons.map(b=>b.querySelectorAll('img').length)"
        )
        == seen
    )
    assert (
        "".join(z["reading"] for z in data["runs"])
        == pg.locator("#outputText").text_content()
        if n
        else not seen
    )


def intervene(pg, answer, log, key, out):
    steps = log["translation"]["runs"]
    first = next(
        (i for i, z in enumerate(steps) if any(c.isdigit() for c in z["reading"])), 0
    )
    low = steps[first]["start"]
    alt = "6" if steps[first]["reading"] == "9" else "9"
    pg.locator("#trail button").nth(first).click()
    pg.locator("#newMark").fill(alt)
    pg.locator("#replaceRun").click()
    pg.locator("#undo").wait_for()
    edit = json.loads(old.pull(pg, "log"))
    assert edit["intervened_at"] == first
    assert edit["input_sha256"] == log["input_sha256"]
    reply = old.pull(pg, "save")
    initial = PairedStrip.loads(b64decode(answer["packet"]))
    changed = PairedStrip.loads(reply)
    assert initial.original.cells[:low] == changed.original.cells[:low]
    assert initial.reading.cells[:low] == changed.reading.cells[:low]
    assert changed.reading.cells[low] != initial.reading.cells[low]
    e = edit["translation"]["runs"]
    assert steps[:first] == e[:first] and e[first]["prefix"] == steps[first]["prefix"]
    assert e[first]["reading"] == alt and edit["translation"]["edited"] == 1
    positions = sum(
        i["written"] != j["written"] for i, j in zip(steps[first + 1 :], e[first + 1 :])
    ) + abs(len(steps) - len(e))
    after = e[first + 1 :] or [edit["translation"]["parts"][0]["end_action"]]
    before = steps[first + 1 :] or [log["translation"]["parts"][0]["end_action"]]
    probability = bool(
        after[0]
        and before[0]
        and after[0]["choices"][0]["mass"] != before[0]["choices"][0]["mass"]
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
            observations[tag]["runs"] = len(trace["translation"]["runs"])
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
    old_c = s.old.prior("inputs")
    photos = s.initial.read("photos", old_c["photos"])
    roster = s.initial.read("reservation", old_c["reservation"])
    camera = s.old.read("camera", doc["camera"])
    test = s.old.read("reservation", camera["reservation"])
    runs = list(s.rows(doc, emit.ROWS))
    prior = {
        (v["panel"], v["id"]): v
        for v in s.rows(doc, emit.ACCESS)
        if v["view"] == "picture"
    }
    todo = [
        (a, s.initial.file(r, f), s.initial.rows(r, z))
        for a, r, f, z in read.offered(photos, roster)
    ]
    todo.append(
        (
            "document",
            s.old.file(test, reserve.PHOTOS),
            (r for r in s.old.rows(test, reserve.ROWS) if not r["section"]),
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
                record = (
                    runs[addr]["answers"][doc["method"]] if addr is not None else None
                )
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


def main(digest, app):
    t, b = s.begin(
        "browser",
        c.check(s.path("audit"), digest),
        c.check(s.A / "application.md", APPLICATION),
        *prior.bindings(app),
        *emit.BINDINGS,
        s.R / "browser.py",
        "tools/ilm-draft",
        *(s.E / k for k in ("desk.py", "runtime.py", "cli.py", "runs.js", "runs.css")),
        gpu=True,
    )
    audit = s.read("audit", digest)
    out = s.read("outputs", audit["outputs"])
    assert app == installation.BROWSER and out["choice"] == runtime.CHOICE
    config = dict(
        numerical=audit["numerical"],
        method=out["method"],
        choice=out["choice"],
        assets=[runtime.DELTA, runtime.SOURCE, runtime.BANK],
        camera=installation.installed()[1]["sha"],
        reader_browser=app,
    )
    assert config["method"] == "adapted_run"
    receipts = {}
    assets = {}
    obs = {}
    meter = s.earlier.energy.energy()
    tick = perf_counter()
    with desk.session() as instance:
        assert instance.reader.patch == config["camera"]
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
            assert (
                row["sha"] == obs["phone"][k]["sha"]
                and row["stop"] == obs["phone"][k]["stop"]
            )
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
        numerical=audit["numerical"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
