"""Local acceptance using the controls and the visible thread of emitted glyphs.

No post-edit, reference or training data go into the application. The English
examples below are authored for the interface. Benchmark observations stay private.
"""

from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Thread
import time
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from equisymbol.ink_translation import desk, service
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Glyph
from research.open_reading import browser as reader, site
from tools.read_glyphs import ENGINE
from . import book, emit, read, study as s
from .study import c

SIZE = 4
AUTHORED = [
    "The library closes at six on Sunday. Please return your books before then.",
    "The train to Shanghai leaves at 8:15 on Friday morning.",
    "Please bring two bottles of water and three clean towels.",
    "I paid 29 dollars for two tickets, including the booking fee.",
    "The bridge is closed today, so we will walk along the river.",
    "Nora bought a new notebook, but she did not buy a pen.",
    "The museum will be open from 9 am to 5 pm on October 12. Children under 12 can enter for free.",
    "At the end of the meeting, Alice handed the key to Mei and left before anyone could ask her a question.",
]
PASSAGE = "The park opens every morning at eight. Visitors can rent bicycles at the south gate. Take the river path to the oldest bridge in the city. On the other side of the bridge you can buy bread, fruit and tea. The last boat for the island leaves at four in the afternoon. The return trip takes about thirty minutes."


_wire = []


@contextmanager
def local(session):
    with service.Local(session) as app:
        # Chromium does not retain a body consumed as an NDJSON stream.
        # Compare the visible DOM and downloads with the same events at send.
        class Observed(app.RequestHandlerClass):
            def do_POST(self):
                _wire.clear()
                return super().do_POST()

            def push(self, **data):
                _wire.append(json.dumps(data, ensure_ascii=False, allow_nan=False))
                return super().push(**data)

        app.RequestHandlerClass = Observed
        owner = Thread(target=app.serve_forever, args=(0.16,))
        owner.start()
        try:
            yield app.url + "/"
        finally:
            app.shutdown()
            owner.join(5)
            assert not owner.is_alive()


def clear(page, mode):
    page.locator("#clear").click()
    page.locator(f"input[value='{mode}']").check()


def attach(page, data, name, target="p"):
    page.locator("#" + target + "File").set_input_files(reader.named(name, data))
    if name.endswith((".txt", ".json")):
        page.wait_for_function(
            "id=>document.getElementById(id).value.length>0", arg=target
        )
    else:
        page.locator("#" + target + "Remove").wait_for()


def pull(page, id_):
    with page.expect_download() as pending:
        page.locator("#" + id_).click()
    return Path(pending.value.path()).read_bytes()


def run(page, operation, *, allow_empty=False):
    t = time.perf_counter()
    with page.expect_response(lambda x: x.url.endswith("/read")) as request:
        page.locator("#submit").click()
    response = request.value
    page.wait_for_function("()=>!document.querySelector('#submit').disabled")
    lines = [json.loads(x) for x in _wire]
    if page.locator("#error").is_visible():
        raise AssertionError("Request did not produce its original response")
    assert response.ok and lines and lines[-1]["event"] == "result"
    result = lines.pop()
    trace = result["trace"]
    assert trace["operation"] == operation
    out = result["source" if operation == "read" else "answer"]
    if out is None:
        assert allow_empty and trace["status"] == "empty" and not lines
        return trace, None, result["source"], time.perf_counter() - t
    packet = b64decode(out["packet"])
    assert (
        pull(page, "save") == packet
        and c.digest(packet) == trace["reply_sha256"] == out["sha"]
    )
    assert page.locator("#outputText").text_content() == out["text"]
    assert json.loads(pull(page, "log")) == trace
    raw = PairedStrip.loads(packet)
    if operation == "translate":
        actual = page.locator("#trail img").evaluate_all(
            "tiles=>tiles.map(x=>x.src.split(',')[1])"
        )
        assert len(actual) == len(raw) == len(lines) == trace["translation"]["glyphs"]
        for i, (event, data, mark) in enumerate(
            zip(lines, actual, raw.reading.cells, strict=True)
        ):
            assert event == dict(event="glyph", position=i, png=data)
            with Image.open(BytesIO(b64decode(data))) as im:
                assert Glyph.from_image(im).digest == mark.digest
    else:
        assert not lines
        if operation == "answer":
            pair = PairedStrip.loads(b64decode(result["source"]["packet"]))
            assert pair.select(*trace["bounds"]) == raw
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    return trace, out, result["source"], time.perf_counter() - t


def describe(record, wall):
    trace, x = record
    return dict(
        text=x["text"] if x else "",
        sha=x["sha"] if x else None,
        served_s=trace["seconds"],
        browser_s=wall,
        stop=[v["stop"] for v in trace.get("translation", {}).get("parts", [])],
        bounds=trace.get("bounds"),
        original=trace["input_sha256"],
    )


def demonstration(pg, name, examples):
    observations = {}

    def snap(kind):
        pg.evaluate("window.scrollTo(0,0)")
        examples[name + "-" + kind + ".png"] = pg.screenshot(full_page=True)

    def obtain(label, mode):
        trace, x, z, wall = run(pg, mode)
        observations[label] = describe((trace, x), wall)
        return x, z

    clear(pg, "translate")
    pg.locator("#group").click()
    pg.locator("#pRemove").wait_for()
    x, z = obtain("image", "translate")
    original = b64decode(z["packet"])
    out_hash = x["sha"]
    issued = b64decode(x["packet"])
    examples[name + "-translation.eqr"] = issued
    examples[name + "-source.eqr"] = original
    examples[name + "-reply.png"] = b64decode(x["marks"])
    snap("writer")
    pg.locator("#reuse").click()
    pg.locator("input[value='read']").check()
    y, _ = obtain("reopen", "read")
    assert y["sha"] == out_hash and x["text"] == y["text"]
    clear(pg, "read")
    attach(pg, issued, "translation.eqr")
    check, _ = obtain("saved", "read")
    assert check["sha"] == out_hash
    clear(pg, "translate")
    attach(pg, original, "original.eqr")
    second, _ = obtain("second", "translate")
    assert second["sha"] == out_hash
    # Each glyph of the proposed reading has a usable direct address on this page.
    clear(pg, "translate")
    attach(pg, b64decode(z["mark_stream"]), "marks.eqg")
    third, _ = obtain("marks", "translate")
    assert third["sha"] == out_hash
    clear(pg, "translate")
    assert z["ids"] is not None
    pg.locator("#pType").select_option("tokens")
    pg.locator("#p").fill(json.dumps(z["ids"]))
    fourth, _ = obtain("ids", "translate")
    assert fourth["sha"] == out_hash
    clear(pg, "translate")
    pg.locator("#p").fill(site.PRINTS["en"][0])
    obtain("typed", "translate")
    for lang, button in [("en", "group"), ("zh", "visit")]:
        clear(pg, "answer")
        pg.locator("#" + button).click()
        pg.locator("#pRemove").wait_for()
        rep, src = obtain(lang, "answer")
        assert rep["text"] == reader.DEMO[lang]
        if lang == "zh":
            snap("quote")
        clear(pg, "answer")
        attach(pg, b64decode(src["packet"]), "picture.eqr")
        prompt = site.r.print_page(reader.OTHER[lang], lang)
        attach(pg, prompt, "query.png", "q")
        obtain(lang + "_second", "answer")
    clear(pg, "read")
    custom = reader.custom()
    attach(pg, custom.eqr, "impression.eqr")
    odd, _ = obtain("unencoded", "read")
    assert PairedStrip.loads(b64decode(odd["packet"])) == custom
    clear(pg, "translate")
    pg.locator("#p").fill(PASSAGE)
    obtain("long", "translate")
    assert len(observations["long"]["stop"]) > 1
    # A corrupt saved strip must fail without recycling the preceding answer.
    clear(pg, "read")
    attach(pg, issued[:-1] + bytes([issued[-1] ^ 1]), "changed.eqr")
    pg.locator("#submit").click()
    pg.locator("#error").wait_for()
    assert not pg.locator("#ready").is_visible()
    clear(pg, "read")
    return observations


def benchmark(pg, arm, doc, release):
    inputs = list(s.rows(doc, read.PACKETS))
    replies = list(s.rows(release, emit.OUTPUT))
    idx = {
        (x["panel"], x["order"]): x
        for x in s.rows(release, "routes.jsonl.gz")
        if x["view"] == "picture"
    }
    scores = []
    photos = s.read("photos", doc["photos"])
    roster = s.read("reservation", doc["reservation"])
    for kind, src, key, _ in read.offered(photos, roster):
        with ZipFile(s.file(src, key)) as archive:
            for row in [r for r in inputs if r["panel"] == kind][:SIZE]:
                meta = idx[kind, row["order"]]
                address = meta["writer"]
                identity = meta["identity"]
                pixels = archive.read(row["photo"] + ".png")
                assert c.digest(pixels) == row["photo"]
                clear(pg, "translate")
                attach(pg, pixels, "source.png")
                if address is None:
                    scores.append(
                        dict(
                            panel=kind,
                            photo=row["photo"],
                            status=row["picture"]["status"],
                        )
                    )
                    pg.locator("#submit").click()
                    pg.wait_for_function(
                        "()=>!document.querySelector('#submit').disabled"
                    )
                    scores[-1]["fallback"] = (
                        "declined" if pg.locator("#error").is_visible() else "attempted"
                    )
                    continue
                trace, x, orig, wall = run(pg, "translate", allow_empty=True)
                assert orig["sha"] == identity == row["picture"]["packet"]
                saved = replies[address]["answers"][arm]
                result = describe((trace, x), wall)
                equal = (
                    result["text"] == saved["text"]
                    and result["sha"] == saved["packet"]
                    and result["stop"] == [saved["stop"]]
                )
                # The product uses CPU singletons. Never replace a different
                # GPU batched reply or transfer its quality credit.
                scores.append(
                    dict(
                        panel=kind,
                        photo=row["photo"],
                        status="attempt",
                        answer=result["sha"],
                        source=identity,
                        original=saved["packet"],
                        stop=result["stop"],
                        match=equal,
                        browser_s=wall,
                        served_s=trace["seconds"],
                    )
                )
    return scores


def attach_writer(release, arm):
    model = s.read(arm, release[arm])
    data = s.read("book", model["book"])
    path = arm + ".safetensors"
    s.file(model, path)
    s.file(data, book.FILE)
    spec = dict(
        verified=True,
        arm=arm,
        weights=model["files"][path],
        vocabulary=data["files"][book.FILE],
        frozen=release[arm],
        trainable=model["params"],
    )
    return spec


def main(pin):
    torch.set_num_threads(1)
    t, b = s.begin(
        "browser",
        c.check(s.path("audit"), pin),
        s.R / "browser.py",
        *(s.R / (key + ".py") for key in ("read", "emit", "book")),
        *(
            s.E / (k + ".py")
            for k in ("cli", "desk", "model", "pen", "runtime", "reading", "service")
        ),
        *(s.E / "ui" / k for k in ("index.html", *service.PUBLIC)),
        "tools/ilm-translate",
        "tools/read_glyphs.py",
        *(f.relative_to(Path.cwd()) for f in ENGINE),
        s.earlier.R / "browser.py",
        s.earlier.R / "site.py",
    )
    audit = s.read("audit", pin)
    score = s.read("score", audit["score"])
    choice = score["gates"]["order"]["preferred"]
    arm = choice or "write"
    release = s.read("outputs", audit["outputs"])
    doc = s.read("inputs", release["inputs"])
    spec = attach_writer(release, arm)
    spec["audit"] = pin
    index = s.W / "testing.json"
    encoded = (json.dumps(spec, sort_keys=True, indent=2) + "\n").encode()
    if index.exists():
        assert index.read_bytes() == encoded
    else:
        c.install(index, lambda out: out.write(encoded))
    observations = {}
    files = {}
    examples = {}
    probes = []
    start = time.perf_counter()
    with desk.Session(index=index) as session:
        init = time.perf_counter() - start
        with local(session) as url, sync_playwright() as player:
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
                for name in ("desktop", "phone"):
                    phone = name == "phone"
                    context = browser.new_context(
                        viewport=dict(
                            width=390 if phone else 1430, height=844 if phone else 1000
                        ),
                        locale="zh-CN" if phone else "en-US",
                        has_touch=phone,
                        is_mobile=phone,
                        accept_downloads=True,
                    )
                    pg = context.new_page()
                    pg.set_default_timeout(40000)
                    errors = []
                    requests = []
                    pg.on("pageerror", lambda err: errors.append(str(err)))
                    pg.on("request", lambda req: requests.append(req.url))
                    pg.goto(url)
                    observations[name] = demonstration(pg, name, examples)
                    if not phone:
                        for i, line in enumerate(AUTHORED):
                            clear(pg, "translate")
                            pg.locator("#p").fill(line)
                            trace, x, _, wall = run(pg, "translate", allow_empty=True)
                            probes.append(
                                dict(source=line, **describe((trace, x), wall))
                            )
                            if x:
                                examples[f"sample-{i}.eqr"] = b64decode(x["packet"])
                                examples[f"sample-{i}.png"] = b64decode(x["marks"])
                        original = benchmark(pg, arm, doc, release)
                    assert not errors and all(u.startswith(url) for u in requests)
                    context.close()
            finally:
                browser.close()
    assert not torch.cuda.is_initialized()
    for key, item in observations["desktop"].items():
        assert observations["phone"][key]["sha"] == item["sha"]
    assert set(observations["desktop"]) == set(observations["phone"])
    counts = {
        k: dict(
            Counter(
                ("same" if e.get("match") else "different")
                if e["status"] == "attempt"
                else e["status"]
                for e in original
                if e["panel"] == k
            )
        )
        for k in read.PANELS
    }
    for name, raw in examples.items():
        target = s.A / "examples" / name
        if target.exists():
            assert target.read_bytes() == raw
        else:
            c.install(target, lambda out: out.write(raw))
        files[name] = c.digest(raw)
    print(
        "registration",
        arm,
        choice,
        "counts",
        counts,
        "screens",
        len(files),
        "cases per width",
        len(observations["phone"]),
        flush=True,
    )
    s.finish(
        "browser",
        t,
        b,
        arm=arm,
        eligible=choice is not None,
        audit=pin,
        spec=spec,
        score=audit["score"],
        browser=version,
        restore_s=init,
        reader=session.reader.model,
        checks=observations,
        probes=probes,
        original=original,
        counts=counts,
        example_files=files,
        remote_requests=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
