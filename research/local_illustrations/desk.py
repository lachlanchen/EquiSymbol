"""Direct and browser replay on two studied subjects in three editions, including misses."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from playwright.sync_api import sync_playwright
import torch
from equisymbol import illustrated_room as ui, read_illustrated as cli
from equisymbol.visual_dialogue import illustrated_reading as r, volume
from radial.ilm.tokens import lexicon, vocabulary
from equisymbol.visible_reply import Carrier
from research.pictured_catalogue import desk as old
from research.sightline.desk import clean, Visit, getfile
from research.train_stream_corpus import energy
from . import study as s
from .study import c


class Desk(ui.Room):
    def dispatch(self, key, msg, send):
        result = super().dispatch(key, msg, send)
        if msg["op"] == "drawings":
            self.last = result["illustration"]
        return result


def direct(actor, folder, questions):
    src = folder / "type"
    (folder / "request.png").write_bytes(old.drawing(questions[1]))
    c.save(
        folder / "tokens.json",
        dict(vocabulary="native", ids=vocabulary().encode(questions[0])),
    )
    events = {}
    times = {}
    for tag, flag, value in [
        ("type", "--text", questions[0]),
        ("tokens", "--tokens", folder / "tokens.json"),
        ("marks", "--glyphs", src / "question/glyphs.eqg"),
        ("image", "--image", src / "question.png"),
        ("reverse", "--image", folder / "request.png"),
    ]:
        dest = folder / tag
        args = cli.arguments(
            [
                "--policy",
                actor.policy,
                "--edition",
                actor.edition,
                flag,
                str(value),
                "--out",
                str(dest),
            ]
        )
        start = s.synchronized(actor)
        summary = cli.invoke(actor, args)
        times[tag] = s.synchronized(actor) - start
        meta = c.read(dest / "reply.json")
        old.payload(meta, dest)
        assert meta["source"] == args.edition and summary["status"] == meta["status"]
        if tag in ("tokens", "marks", "image"):
            basic = events["type"]
            for key in (
                "title",
                "status",
                "rows",
                "trace",
                "direction",
                "fixation",
                "stop",
            ):
                assert basic.get(key) == meta.get(key), key
            for k in (
                "question.png",
                "title.eqg",
                "fixation.eqg",
                "entry.png",
                "answer.eqg",
                "answer.png",
            ):
                assert basic["files"].get(k) == meta["files"].get(k), k
        if actor.edition == "commons":
            for row in meta["rows"]:
                for j in row["credits"]:
                    assert j["page"].startswith(
                        "https://commons.wikimedia.org/wiki/File:"
                    )
                    assert j["license"] in ("CC0", "CC0 1.0", "Public domain")
        events[tag] = meta
    return events, times


class CheckSession(Visit):
    """The online lamp is hidden on a phone. Require the service and visible controls."""

    def __init__(self, web, p):
        self.reader = web.reader
        self.web, self.p = web, p
        self.errors = []
        p.set_default_timeout(20000)
        p.on("pageerror", lambda x: self.errors.append(str(x)))
        p.goto(f"http://127.0.0.1:{web.server_port}/")
        p.wait_for_selector("#status[data-state=on]", state="attached")
        clean(p)
        p.wait_for_selector("#upload:enabled")


def turn(web, browser, folder, tag, ref, question):
    photo = tag == "reverse"
    width = 412 if photo else 1320
    p = browser.new_page(
        viewport=dict(width=width, height=950),
        locale="zh-CN" if photo else "en-US",
        accept_downloads=True,
    )
    try:
        visit = CheckSession(web, p)
        print(tag, "opened", flush=True)
        if photo:
            visit.take(folder / "request.png", question=True)
        else:
            p.locator("#query").fill(question)
        p.locator("#drawings").click()
        clean(p)
        print(tag, "answered", flush=True)
        p.wait_for_selector(".book-sources")
        p.evaluate("Promise.all(Array.from(document.images,x=>x.src?x.decode():null))")
        p.locator(".book-heading").scroll_into_view_if_needed()
        events = web.last
        rec = json.loads(json.dumps(events["record"]))
        for field in (
            "files",
            "title",
            "direction",
            "status",
            "stop",
            "trace",
            "rows",
            "fixation",
        ):
            assert rec.get(field) == ref.get(field), field
        for name, body in events["pictures"].items():
            assert ui.old.base.decoded(body) == (folder / tag / name).read_bytes()
        cells = p.locator(".book-grid img")
        assert cells.count() == len(rec["rows"])
        for i, row in enumerate(rec["rows"]):
            assert cells.nth(i).get_attribute("alt") == row["label"]
            assert (
                cells.nth(i).get_attribute("src").partition(",")[2]
                == events["pictures"][row["original"]]
            )
        links = p.locator(".book-grid a.credit").evaluate_all(
            "els=>els.map(e=>e.getAttribute('href'))"
        )
        expected = [
            a["page"]
            for row in rec["rows"]
            for a in row["credits"]
            if str(a.get("page", "")).startswith(
                "https://commons.wikimedia.org/wiki/File:"
            )
        ]
        assert links == expected
        current = p.evaluate("[window.innerWidth,document.documentElement.scrollWidth]")
        assert current == [width, width]
        p.screenshot(path=folder / (tag + ".png"))
        p.locator(".book-sources summary").click()
        if "fixation.png" in rec["files"]:
            p.wait_for_selector(".patch img")
            assert (
                p.locator(".patch img").get_attribute("src").partition(",")[2]
                == events["pictures"]["fixation.png"]
            )
        p.locator(".book-sources summary").click()
        replay = False
        if "answer.eqg" in rec["files"]:
            actions = p.locator(".book-turn > .actions button")
            data = getfile(p, actions.nth(0), folder / (tag + ".eqg"))
            assert c.digest(data) == ref["files"]["answer.eqg"]
            if rec["rows"]:
                actions.nth(2).click()
                clean(p)
                print(tag, "reuse", flush=True)
                p.wait_for_selector("#askPic[src]")
                expected = Carrier.receive(lexicon(), data)
                tab_id = p.evaluate("state.tab")
                [live] = [x for _, x in web.tabs.values() if x.token == tab_id]
                assert live.slot["question"].glyphs == expected.ink
                replay = True
        assert not visit.errors
        return dict(
            width=width,
            screenshot=c.sha(folder / (tag + ".png")),
            links=len(links),
            saved="answer.eqg" in rec["files"],
            reused=replay,
            rows=cells.count(),
            seconds=events["seconds"],
        )
    finally:
        p.close()


def run(reader, root, browser):
    cases = {}
    for name in ("commons", "fit", "expanded"):
        with r.atlas_book.open_book(name) as edition:
            actor = r.Reader(
                reader.reader,
                reader.pointer,
                reader.caption,
                edition,
                name,
                reader.policy,
                direction=reader.direction,
                eye=reader.eye,
            )
            pair = {}
            for key, ch in (("water", "水"), ("sun", "日")):
                requests = tuple(q.replace("水", ch) for q in old.QUESTIONS)
                home = root / name / key
                home.mkdir(parents=True)
                page = edition.lookup(ch)
                target = (
                    volume.table(edition, page)[0]
                    if page and page.head == ch and volume.pictures(page)
                    else None
                )
                responses, times = direct(actor, home, requests)
                scores = {}
                for tag, m in responses.items():
                    base = old.score(target, m, tag == "reverse")
                    base.update(
                        heading=m["title"]["name"] == ch,
                        correct_decline=bool(
                            target is None
                            and m["title"]["name"] == ch
                            and m["status"] == "missing"
                        ),
                        status=m["status"],
                        used=m["model"]["called_general"],
                        match=m["title"]["source"],
                    )
                    scores[tag] = base
                print(reader.policy, name, key, "direct", flush=True)
                with Desk(actor.reader, actor, 0) as web, ThreadPoolExecutor(
                    max_workers=1
                ) as worker:
                    thread = worker.submit(web.serve_forever)
                    try:
                        shown = {
                            tag: turn(
                                web, browser, home, tag, responses[tag], requests[i]
                            )
                            for i, tag in enumerate(("type", "reverse"))
                        }
                    finally:
                        web.shutdown()
                        thread.result()
                pair[key] = dict(api=scores, seconds=times, web=shown)
                print(reader.policy, name, key, "web", flush=True)
            cases[name] = pair
    return cases


def main(pin):
    t = s.begin("desk", True)
    rec, b = s.load("recount", pin)
    result, _ = s.load("result", rec["result"])
    verified, _ = s.load("verified", result["verified"])
    doc, _ = s.load("local", verified["local"])
    assert doc["fit"] == cli.weights()
    root = s.HOME / "desk"
    if root.exists():
        raise FileExistsError(root)
    public = ui.old.HERE.relative_to(Path.cwd())
    bindings = b | c.pins(
        [
            s.R / "desk.py",
            "research/pictured_catalogue/desk.py",
            "research/sightline/desk.py",
            *(
                "equisymbol/" + x + ".py"
                for x in (
                    "read_illustrated",
                    "illustrated_room",
                    "catalogue_room",
                    "illustrated_release",
                    "sightline_room",
                )
            ),
            *(public / k for k in ("subject.js", "subject.css", "library.css")),
            *[p for p in Path("equisymbol/sightline_ui").iterdir() if p.is_file()],
            r.atlas_book.PUBLIC.relative_to(Path.cwd()),
            c.M / "reference_book.py",
            c.M / "characters.py",
        ]
    )
    board = [energy([0])]
    with TemporaryDirectory(dir=s.HOME) as tmp:
        work = Path(tmp) / "ready"
        cases = {}
        with sync_playwright() as engine:
            browser = engine.chromium.launch(headless=True, args=["--disable-gpu"])
            try:
                version = browser.version
                for path in ("local", "deferred"):
                    start = perf_counter()
                    with r.opened(cli.weights(), path, "commons") as reader:
                        load = s.synchronized(reader) - start
                        if path == "local":
                            assert not torch.cuda.is_initialized()
                        cases[path] = dict(
                            restore_s=load, results=run(reader, work / path, browser)
                        )
                        s.synchronized(reader)
                        board.append(energy([0]))
                    del reader
                peak = torch.cuda.max_memory_allocated()
            finally:
                browser.close()
        hashes = {
            str(p.relative_to(work)): c.sha(p) for p in work.rglob("*") if p.is_file()
        }
        work.rename(root)
    s.publish(
        "desk",
        t,
        bindings,
        recount=pin,
        chromium=version,
        examples=cases,
        board=board,
        peak=peak,
        direct=60,
        interactive=24,
        private_digests=hashes,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
