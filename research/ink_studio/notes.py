"""Read the earlier note and question photographs together as one raw visual stream."""

from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

from playwright.sync_api import sync_playwright
from equisymbol import ink_studio as desk
from radial.stream_folio import Folio, png
from research.visual_dialogue import common as c
from research.sight import examples
from . import verify

E = c.BASE / "ink-studio"
W = c.HOME / "ink-studio"
URL = "http://127.0.0.1:8187/write"


def add(tab, field, raw):
    code = "jpeg" if field == 2 else "png"
    with tab.expect_file_chooser() as event:
        tab.locator("#question button[title='Add a page image']").click()
    event.value.set_files(
        dict(name="picture." + code, mimeType="image/" + code, buffer=raw)
    )
    tab.wait_for_function(
        "n=>document.querySelectorAll('#question img').length===n&&!document.getElementById('write').disabled",
        arg=field,
    )


def request(tab, raw_page, raw_question):
    tab.goto(URL)
    tab.wait_for_function(
        "()=>document.getElementById('hash').textContent.includes('SHA-256')"
    )
    add(tab, 1, raw_page)
    tab.locator("#question textarea").fill("\n")
    add(tab, 2, raw_question)
    assert tab.locator("#maximum").input_value() == "48"
    start = perf_counter()
    with tab.expect_response(
        lambda obj: obj.url.endswith("/page")
        and obj.request.post_data_json["op"] == "ink.write"
    ) as event:
        tab.locator("#write").click()
    res = event.value
    sent = res.request.post_data_json
    assert sent["question"] == [
        {"image": verify.payload(raw_page)},
        {"text": "\n"},
        {"image": verify.payload(raw_question)},
    ]
    assert not any(sent.get(k) for k in ["source", "history", "edits"])
    tab.wait_for_function("()=>!document.getElementById('write').disabled")
    elapsed = perf_counter() - start
    data = res.json()
    assert (
        res.status == 200
        and data.get("writer")
        and data["maximum"] == 48
        and data["source"] is None
    )
    assert not tab.locator("#message.bad").is_visible()
    return data, elapsed


def verify_output(tab, report, files):
    b = report["answer"]
    actual = []
    for i, k in enumerate(b["frames"], 1):
        name = "Framed PNG" if len(b["frames"]) == 1 else "Frame " + str(i)
        link = tab.get_by_role("link", name=name, exact=True)
        with tab.expect_download() as item:
            link.click()
        raw = Path(item.value.path()).read_bytes()
        assert raw == files[k]
        actual.append(raw)
    reply = Folio.join(tuple(actual)) if actual else Folio(())
    verify.check_frames(b, files, reply)
    if len(reply):
        assert files[b["preview"]] == png(reply.canvas(columns=min(len(reply), 16)))
    s = report["spelling"]
    text = (
        s["text"]
        if s["text"] is not None
        else "".join(v if v is not None else "□" for v in s["letters"])
    )
    assert tab.locator("#transcript").text_content() == text
    return text


def run(tab, k, v, q, where, visible, release):
    name = f"{k}-{v}-{q}"
    scene, picture, _, reference = examples.sources(k, v, q)
    data, elapsed = request(tab, scene, picture)
    assert data["writer"] == release
    raw = {}
    for file, payload in data["files"].items():
        raw[file] = b64decode(payload["data"], validate=True)
        assert c.digest(raw[file]) == payload["sha256"]
    text = verify_output(tab, data, raw)
    trace = c.save(where / (name + ".json"), data)
    tab.evaluate(
        "async()=>{await document.fonts.ready; await Promise.all([...document.images].filter(i=>i.src&&i.clientWidth).map(i=>i.decode()));}"
    )
    screen = tab.screenshot(full_page=True, animations="disabled")
    proof = c.install(where / (name + ".png"), lambda f: f.write(screen))
    published = {}
    if k in ("parcel", "train") and v == q == 0:
        published["screen"] = c.install(
            visible / (name + ".png"), lambda f: f.write(screen)
        )
    for label, a in [
        ("input", data["question"]["original"]),
        ("reply", data["answer"]),
    ]:
        if a["count"]:
            published[label] = c.install(
                visible / (name + "-" + label + ".png"),
                lambda f: f.write(raw[a["preview"]]),
            )
    exact = data["stop"] == "eos" and data["spelling"]["text"] == reference
    print(name, data["stop"], exact, round(elapsed, 3), flush=True)
    return dict(
        note=k,
        version=v,
        question=q,
        received=c.digest(picture),
        scene=c.digest(scene),
        evidence=proof,
        record=trace,
        text=text,
        visible=data["answer"]["fingerprint"],
        stop=data["stop"],
        exact=exact,
        holes=data["spelling"]["holes"],
        request_s=elapsed,
        load_s=data["load_seconds"],
        prepare_s=data["prepare_seconds"],
        write_s=data["write_seconds"],
        published=published,
    )


def summary(rows):
    index = {(r["note"], r["version"], r["question"]): r for r in rows}
    assert len(index) == len(rows) == 16
    pairs = changes = swaps = 0
    for k in examples.NOTES:
        for i in range(2):
            x, y = index[k, i, 0], index[k, i, 1]
            assert x["received"] != y["received"] and x["scene"] == y["scene"]
            pairs += x["exact"] and y["exact"]
            changes += x["visible"] != y["visible"]
            x, y = index[k, 0, i], index[k, 1, i]
            assert x["received"] == y["received"] and x["scene"] != y["scene"]
            swaps += x["visible"] != y["visible"]
    return dict(
        exact=sum(r["exact"] for r in rows),
        pairs=pairs,
        change_question=changes,
        change_page=swaps,
        ended=sum(r["stop"] == "eos" for r in rows),
    )


def main(plan, service):
    start = c.start()
    keys = {
        str(E / "notes.md"): plan,
        str(verify.REPORT): service,
        **c.pins(
            [
                "research/ink_studio/notes.py",
                "research/ink_studio/verify.py",
                "equisymbol/ink_studio.py",
                "research/sight/examples.py",
                *Path("equisymbol/ink_ui").glob("*.*"),
            ]
        ),
    }
    c.verify(keys)
    release = c.read(verify.REPORT, service)["release"]
    assert release == desk.release(release["decision"], release["interface"])
    examples.reproduce()
    W.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=W) as tmp:
        public = Path(tmp) / "public"
        private = Path(tmp) / "private"
        public.mkdir()
        private.mkdir()
        with sync_playwright() as env:
            browser = env.chromium.launch(
                headless=True, args=["--disable-gpu", "--disable-background-networking"]
            )
            try:
                tab = browser.new_page(
                    viewport=dict(width=1392, height=1040), accept_downloads=True
                )
                tab.set_default_timeout(100000)
                problems = []
                tab.on("pageerror", lambda e: problems.append(str(e)))
                rows = [
                    run(tab, k, v, q, private, public, release)
                    for k in examples.NOTES
                    for v in (0, 1)
                    for q in (0, 1)
                ]
                assert not problems
            finally:
                browser.close()
        totals = summary(rows)
        c.verify(keys)
        public.rename(E / "photos")
        private.rename(W / "photos")
    print(
        totals,
        c.save(
            E / "notes.json",
            dict(
                bindings=keys,
                writer=release,
                totals=totals,
                rows=rows,
                cost=c.cost(start),
            ),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
