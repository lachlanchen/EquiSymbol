"""Single-request readback in the local writing application, including inline pictures."""

from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
from io import BytesIO
import json
import sys
from threading import Thread
from time import perf_counter
from zipfile import ZipFile
from PIL import Image
from playwright.sync_api import sync_playwright
from radial.stream_folio import Glyph, png
from equisymbol.coherent_reading.reader import Reader
from equisymbol.following_ink import desk as prior
from equisymbol.following_ink.runtime import Engine
from equisymbol.local_glyphs import desk, message
from equisymbol.paired_stream import PairedStrip
from research.following_ink import browser as everyday
from research.ink_translation import browser as old
from research.reading_order import study as ordering
from . import study as s, fit, pictures, emit
from .study import c, fi

PLAN = "e74a02db272d7aa025525a550b8c7706c38fde2c8d4061bc2f954ac7505f6f18"
HELD = "local-checks.jsonl.gz"
TEXT = "Press {1} to continue."
SECOND = "Press {1} twice, then press {2}."
PLAIN = "Open the window."


@contextmanager
def app(studio, menu):
    with desk.Local(studio, menu) as server:

        class Seen(server.RequestHandlerClass):
            def do_POST(self):
                old._wire.clear()
                return super().do_POST()

            def push(self, **data):
                old._wire.append(json.dumps(data, ensure_ascii=False, allow_nan=False))
                return super().push(**data)

        server.RequestHandlerClass = Seen
        worker = Thread(target=server.serve_forever, args=(0.15,))
        worker.start()
        try:
            yield server.url + "/"
        finally:
            server.shutdown()
            worker.join(10)
            assert not worker.is_alive()


def prepare(pg, opt=True):
    old.clear(pg, "translate")
    pg.locator("#keepObjects").set_checked(opt)


def submit(pg, work, allow_failed=False):
    started = perf_counter()
    old._wire.clear()
    pg.locator("#submit").click()
    pg.wait_for_function("()=>!document.querySelector('#submit').disabled")
    lines = [json.loads(line) for line in old._wire]
    if pg.locator("#error").is_visible():
        if allow_failed:
            return dict(failed=True), None, None
        raise AssertionError(
            "Application refused an authored input: "
            + pg.locator("#error").text_content()[:120]
        )
    result = lines.pop()
    assert result["event"] == "result"
    log = result["trace"]
    entry = log["translation"]
    assert log == json.loads(old.pull(pg, "log"))
    original = b64decode(result["source"]["packet"])
    source = message.Message.read(work.writer.ink, work.writer.english, original)
    rep = result["answer"]
    observation = dict(
        failed=False,
        source=c.digest(original),
        glyphs=entry["glyphs"],
        complete=entry["complete"],
        stop=entry["parts"][0]["stop"],
        seconds=perf_counter() - started,
        actions=entry.get("actions"),
        lengths=entry.get("lengths"),
        returned=entry.get("returned"),
        consistent=entry.get("consistent"),
        answer=None,
    )
    if rep is None:
        assert not lines and log["status"] == "empty"
        return observation, original, None
    answer = old.pull(pg, "save")
    assert (
        answer == b64decode(rep["packet"])
        and c.digest(answer) == rep["sha"] == log["reply_sha256"]
    )
    assert pg.locator("#outputText").text_content() == rep["text"]
    pair = PairedStrip.loads(answer)
    if "temporary" in entry:
        assert len(entry["lengths"]) == len(entry["actions"])
        assert (
            list(source.reopen(work.writer.ink, answer, entry["lengths"]))
            == entry["actions"]
        )
        assert pg.locator("#temporaryReport").count() == 1
    nodes = pg.locator("#trail img").evaluate_all("a=>a.map(x=>x.src.split(',')[1])")
    assert len(pair) == entry["glyphs"]
    for i, (v, r, node) in enumerate(
        zip(pair.original.cells, lines, nodes, strict=True)
    ):
        assert r == dict(event="glyph", position=i, png=node)
        with Image.open(BytesIO(b64decode(node))) as pic:
            assert v == Glyph.from_image(pic)
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    observation.update(answer=c.digest(answer), display=rep["text"])
    observation["seconds"] = perf_counter() - started
    return observation, original, answer


def probe(pg, work, form, shapes, out):
    record = {}

    def check(key, prompt, inputs, active=True):
        prepare(pg, active)
        pg.locator("#p").fill(prompt)
        if inputs:
            files = [
                dict(
                    name="shape%d.png" % i,
                    mimeType="image/png",
                    buffer=png(x.original()),
                )
                for i, x in enumerate(inputs)
            ]
            pg.locator("#smallDrawings").set_input_files(files)
        item, source, answer = submit(pg, work)
        record[key] = item
        if inputs:
            inserted = desk.attach(
                work.writer.ink, prompt, [v.original() for v in inputs]
            )
            assert PairedStrip.loads(inserted) == PairedStrip.loads(source)
        if key in ("one", "two", "double", "literal"):
            shown = json.loads(old._wire[-1])
            for name, raw in (("source", source), ("answer", answer)):
                if not raw:
                    continue
                stem = form + "-" + key + "-" + name
                assert b64decode(shown[name]["packet"]) == raw
                out[stem + ".eqr"] = raw
                out[stem + ".png"] = b64decode(shown[name]["original"])
                with Image.open(BytesIO(out[stem + ".png"])) as full:
                    assert full.format == "PNG" and full.width > 0 and full.height > 0
            if key in ("one", "double"):
                pg.evaluate("window.scrollTo(0,0)")
                out[form + "-" + key + ".png"] = pg.screenshot(full_page=True)
        item["reopened"] = False
        item["intact"] = False
        if answer:
            after = PairedStrip.loads(answer)
            item["intact"] = all(
                tuple(v for v in layer.cells if v in shapes) == tuple(inputs)
                for layer in (after.original, after.reading)
            )
            old.clear(pg, "read")
            old.attach(pg, answer, "reply.eqr")
            _, again, _, _ = old.run(pg, "read")
            assert PairedStrip.loads(b64decode(again["packet"])) == after
            item["reopened"] = True
        return answer

    check("literal", TEXT, [])
    check("one", TEXT, [shapes[0]])
    check("two", TEXT, [shapes[1]])
    check("double", SECOND, shapes[:2])
    on = check("ordinary", PLAIN, [])
    off = check("control", PLAIN, [], False)
    equal = (
        on
        and off
        and PairedStrip.loads(on) == PairedStrip.loads(off)
        and record["ordinary"]["stop"] == record["control"]["stop"]
    )
    return record, dict(
        ordinary=bool(equal),
        identical=record["literal"]["actions"]
        == record["one"]["actions"]
        == record["two"]["actions"],
        intact=all(
            record[k]["intact"] and record[k]["complete"] for k in ("one", "two")
        ),
        readback=all(v["reopened"] for v in record.values()),
    )


def held(pg, work, original, images):
    controls = {
        (x["group"], x["id"]): x
        for x in s.rows(original, emit.DATA)
        if x["system"] == "frame"
    }
    with ZipFile(s.file(images, pictures.FILES)) as src, ZipFile(
        s.file(original, emit.FILES)
    ) as out:
        for entry in list(s.rows(images, pictures.DATA))[:2]:
            for k in (*pictures.GROUPS, "latest"):
                name = "print" if k == "latest" else k
                source = entry["links"][name]
                if not source:
                    yield dict(mode=k, id=entry["id"], failed=True)
                    continue
                prior_packet = pictures.get(src, source)
                raw, filename = (
                    (pictures.get(src, entry["photo"], ".png"), "page.png")
                    if k == "latest"
                    else (prior_packet, "source.eqr")
                )
                prepare(pg)
                old.attach(pg, raw, filename)
                item, active, reply = submit(pg, work, allow_failed=True)
                previous = controls[name, entry["id"]]
                if item["failed"]:
                    yield dict(mode=k, id=entry["id"], failed=True)
                    continue
                prev = (
                    pictures.get(out, previous["packet"])
                    if previous["packet"]
                    else None
                )
                same = (
                    (PairedStrip.loads(prev) == PairedStrip.loads(reply))
                    if prev and reply
                    else prev == reply
                )
                yield dict(
                    mode=k,
                    id=entry["id"],
                    **item,
                    same_page=PairedStrip.loads(prior_packet)
                    == PairedStrip.loads(active),
                    same_answer=same and item["stop"] == previous["stop"],
                    same_actions=item["actions"] == previous["actions"],
                )


def main(pin, writer, addon):
    quality = s.read("audit", pin)
    grade = s.read("score", quality["score"])
    verification = s.read("verification", quality["verification"])
    original = s.read("outputs", verification["outputs"])
    training = s.read("fit", original["fit"])
    images = s.read("pictures", original["pictures"])
    bilingual = fi.read("browser", writer)
    other = ordering.read("browser", addon)
    assert other["writer"] == bilingual["spec"]["weights"] == training["weights"]
    menu = other["enabled"] if other["checked"] and bilingual["eligible"] else []
    t, b = s.begin(
        "browser",
        *fit.bindings(training["parent"]),
        s.R / "browser.py",
        s.E / "insert.js",
        s.E / "desk.py",
        s.E / "application.py",
        "tools/ilm-messages",
        "equisymbol/reading_order/application.py",
        "equisymbol/reading_order/compare.js",
        c.check(s.A / "application.md", PLAN),
        s.path("verification"),
        s.path("outputs"),
        s.path("audit"),
        s.path("score"),
        s.path("fit"),
        s.path("pictures"),
        ordering.path("browser"),
        fi.path("browser"),
        *everyday.bindings(ordering.READER),
        gpu=True,
        limit=14,
    )
    assert quality["advance"] == grade["advance"]
    _, shapes = pictures.setup()
    out = {}
    frame = training["files"][fit.asset("frame")]
    board = fi.earlier.energy.energy()
    cases = {}
    checks = {}
    start = perf_counter()
    with Reader() as eye:
        engine = Engine.load(
            index=fi.file(bilingual, everyday.INDEX), device="cuda", trial=True
        )
        assert (
            engine.sha == training["weights"]
            and eye.patch == bilingual["spec"]["camera"]
        )
        weights = desk.weight(engine, s.file(training, fit.asset("frame")), frame)
        studio = desk.Studio(prior.Desk(eye, engine), weights, frame)
        startup = perf_counter() - start
        with app(studio, menu) as url, sync_playwright() as play:
            client = play.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-extensions",
                    "--disable-background-networking",
                ],
            )
            try:
                version = client.version
                for mobile in (False, True):
                    key = "phone" if mobile else "desktop"
                    context = client.new_context(
                        viewport={
                            "width": 390 if mobile else 1430,
                            "height": 844 if mobile else 1010,
                        },
                        locale="zh-CN" if mobile else "en-US",
                        is_mobile=mobile,
                        has_touch=mobile,
                        accept_downloads=True,
                    )
                    pg = context.new_page()
                    pg.set_default_timeout(70000)
                    errors = []
                    traffic = []
                    pg.on("pageerror", lambda e: errors.append(str(e)))
                    pg.on("request", lambda r: traffic.append(r.url))
                    pg.goto(url)
                    cases[key], checks[key] = probe(pg, studio, key, shapes, out)
                    print(key, checks[key], flush=True)
                    if not mobile:
                        rows = list(held(pg, studio, original, images))
                    # Newly attached drawings load from in-memory object URLs on this origin.
                    local_blob = "blob:" + url
                    assert not errors and all(
                        x.startswith((url, local_blob)) for x in traffic
                    )
                    print(
                        "Local attachments",
                        sum(u.startswith(local_blob) for u in traffic),
                        flush=True,
                    )
                    context.close()
            finally:
                client.close()
    for k, v in cases["desktop"].items():
        assert all(
            v[q] == cases["phone"][k][q]
            for q in ("actions", "stop", "answer", "reopened", "intact")
        )
    assert len(rows) == 10
    totals = {
        k: Counter(
            "both" if v.get("same_page") and v.get("same_answer") else "changed"
            for v in rows
            if v["mode"] == k
        )
        for k in (*pictures.GROUPS, "latest")
    }
    print(totals, flush=True)
    samples = {}
    for name, raw in out.items():
        path = s.A / "examples" / name
        if not path.exists():
            c.install(path, lambda f: f.write(raw))
        samples[name] = c.sha(c.check(path, c.digest(raw)))
    eligible = (
        quality["advance"]
        and bilingual["eligible"]
        and all(all(z.values()) for z in checks.values())
    )
    s.finish(
        "browser",
        t,
        b,
        board=board,
        audit=pin,
        fit=original["fit"],
        addon=addon,
        writer=writer,
        ui=c.digest(desk.ui(menu)),
        menu=menu,
        eligible=eligible,
        frame=frame,
        version=version,
        files={HELD: c.rows(s.W / HELD, rows)},
        started=startup,
        examples=cases,
        tests=checks,
        checks=totals,
        assets=samples,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
