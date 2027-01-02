"""Enter one 4B body, switch tasks, and close it after a live browser replay."""

from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import torch
from playwright.sync_api import sync_playwright
from equisymbol.answer_runs import release
from equisymbol.letter_parts import desk as latin
from equisymbol.phrase_ink import desk as original
from equisymbol.studio_ink import active, desk, server
from equisymbol.paired_stream import PairedStrip
from research.ink_pressure import reserve, study as old
from research.open_quote import study as oq
from research.unified_ink import study as ux, capture, write
from research.phrase_ink import learn

from . import study as s, cases, browser
from .study import c


def strokes(unit, sources, answers):
    book = old.read("population", sources["population"])
    originals = reserve.inputs(book)
    # Restore both views of the first passage and its two questions. No
    # transcriptions, generated strings or passages enter the public receipt.
    views = {}
    for item, face, images in reserve.images(book, originals):
        if item["ordinal"] != 0:
            break
        views[face] = images
    assert len(views) == 2
    wanted = [
        x
        for x in ux.rows(answers, write.ANSWERS)
        if x["mode"] == "strokes" and x["i"] == 0
    ]
    assert len(wanted) == 4
    records = []
    with ZipFile(ux.file(sources, capture.FILES)) as pages, ZipFile(
        ux.file(answers, write.PACKETS)
    ) as replies:
        for v in wanted:
            photo = views[v["face"]]
            a = v["answer"]
            assert a and not v["missing"]
            r = unit.submit(
                s.photo(photo[0]),
                "answer",
                s.photo(photo[v["ask"] + 1]),
                layout="strokes",
            )
            for val, name in ((r.source, "p"), (r.question, "q")):
                cases.compare(val, capture.get(pages, v[name]))
            if a["packet"]:
                cases.compare(r.reply, capture.get(replies, a["packet"]))
                cases.compare(r.citation, capture.get(replies, a["quote"]))
            else:
                assert r.reply is r.citation is None
            tr = r.report
            assert (
                tr["bounds"] == a["interval"]
                and tr["status"] == a["status"]
                and tr["writing"]["stop"] == a["stop"]
            )
            assert [i["action"] for i in tr["writing"]["steps"]] == [
                i["action"] for i in a["decisions"]
            ]
            records.append(dict(matched=True, seconds=tr["seconds"]))
    return records


def client(unit, signs, assets):
    result = {}
    failures = []
    traffic = []
    with server.foreground(unit) as live, sync_playwright() as player:
        origin = live.url + "/"
        br = player.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            version = br.version
            for name, w, h in (("desktop", 1360, 955), ("phone", 390, 846)):
                pg = br.new_page(
                    viewport=dict(width=w, height=h),
                    locale="en" if name == "desktop" else "zh-CN",
                    accept_downloads=True,
                )
                pg.set_default_timeout(75000)
                pg.on("pageerror", lambda e: failures.append(str(e)[:120]))
                pg.on("request", lambda req: traffic.append(req.url.startswith(origin)))
                pg.goto(origin)
                result[name] = browser.show(pg, name, assets, signs)
                pg.close()
        finally:
            br.close()
    assert traffic and all(traffic) and not failures, failures
    assert all(
        result["desktop"][k] == result["phone"][k]
        for k in result["desktop"]
        if k != "screen"
    )
    return dict(
        displays=result, version=version, requests=len(traffic), external=0, errors=0
    )


def main(opened, camera):
    t, b = s.begin(
        "trial",
        s.R / "trial.py",
        s.R / "browser.py",
        s.R / "cases.py",
        "research/answer_runs/browser.py",
        "research/phrase_ink/learn.py",
        c.check(oq.path("check"), opened),
        c.check(ux.path("check"), camera),
    )
    result = oq.read("result", oq.read("check", opened)["result"])
    reopened = oq.read("reopen", result["reopen"])
    changed = oq.read("rename", reopened["rename"])
    written = oq.read("responses", changed["responses"])
    state = oq.read("panel", written["panel"])
    actual = oq.read("shared", state["shared"])
    assert actual["files"]["shared.safetensors"] == active.SHARED
    scope = ux.read("result", ux.read("check", camera)["result"])
    ledger = ux.read("reopen", scope["reopen"])
    answers = ux.read("answers", ledger["answers"])
    sources = ux.read("capture", answers["capture"])
    first = s.reading.read("fit", release.FIT)
    meter = s.reading.earlier.energy.energy()
    start = perf_counter()
    assets = {}
    # The caller already holds the project lock. Use the foreground session
    # directly to avoid acquiring it a second time in the CLI wrapper.
    with original.session() as engine:
        entry = latin.Desk(engine)
        unit = desk.Studio(entry)
        entry.tasks.select("reader")
        assert learn.signature(entry.standard.net) == first["terminal"]
        torch.cuda.synchronize()
        restore = perf_counter() - start
        print("loaded", restore, flush=True)
        basic = cases.ordinary(unit)
        print("restored", list(basic), flush=True)
        signs = cases.signs(unit)
        print("signs", signs, flush=True)
        letters = cases.keyboard(unit, signs, assets)
        print("type", len(letters["examples"]), flush=True)
        paired = strokes(unit, sources, answers)
        print("strokes", len(paired), flush=True)
        web = client(unit, signs, assets)
        assert (
            entry.tasks.current == "reader"
            and learn.signature(entry.standard.net) == first["terminal"]
        )
        print("browser", web, flush=True)
    kept = {}
    for name, raw in assets.items():
        assert Path(name).name == name
        if name.endswith(".eqr"):
            PairedStrip.loads(raw)
        dest = s.A / "examples" / name
        kept[name] = c.install(dest, lambda out: out.write(raw))
        assert kept[name] == c.digest(raw)
    s.finish(
        "trial",
        t,
        b,
        meter,
        open_quote=opened,
        unified_ink=camera,
        reading=release.FIT,
        shared=state["shared"],
        load_s=restore,
        ordinary=basic,
        signs=signs,
        typography=letters,
        optical=paired,
        web=web,
        assets=kept,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
