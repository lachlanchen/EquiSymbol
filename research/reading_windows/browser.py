"""Exercise the actual local room with ordinary requests and fresh, model-made streams."""

import statistics
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import ilm_client
from equisymbol.document_eye import notice, passage
from equisymbol.visual_dialogue.reading import opaque
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Folio, Glyph
from research.answer_transfer.verify import crop_coverage
from research.paired_support import browser as earlier
from research.reading_conversation import browser as ui
from research.reading_conversation import notes
from research.reading_paper.browser import server
from research.visual_reading.reserve import Print, encode

from . import long_notices as n
from . import study as s
from .study import c

ENROLL = "0c89b688df95e62679369db2cd7774a8bfc6421f524950116bfced9278ef7f80"
CHANNELS = ("typed", "ids", "stream", "ruled", "clean", "jpeg")
ROOT = earlier.ROOT


def verified(reply, release, reference, picture):
    r = reply.record
    assert (
        r["mode"] == "passage" and r["model"]["release"] == release and reply.complete
    )
    assert r["stop"] == "interval" and r["decision"] is None
    interval = r["location"]["answer"]
    a, b = interval
    assert r["attention"]["windows"] >= 2 and 0 <= a < b <= r["marks"] <= 4096
    answers = {}
    for name, boxes in (
        ("answer", r["positions"]),
        ("reading", r["projection"]),
        ("source", r["fields"]["source"]),
        ("question", r["fields"]["question"]),
    ):
        packet = reply.files[name + ".eqg"]
        png = reply.files[name + ".png"]
        mark = opaque(packet)
        notice.runtime.verify(packet, png, boxes, mark)
        if name != "source" or picture is None:
            assert Folio.read(png) == mark
        answers[name] = mark
    assert (
        len(answers["reading"]) == b - a
        and answers["source"].cells[a:b] == answers["answer"].cells
    )
    if picture is not None:
        with Image.open(BytesIO(picture)) as im:
            cells = tuple(Glyph.from_image(im.crop(box)) for box in r["boxes"])
            assert cells == answers["answer"].cells
    return dict(
        spelled=reference is not None and reply.text == reference,
        high=r["attention"]["above"],
        windows=r["attention"]["windows"],
        index=r["attention"]["index"],
        offered=r["copy"] is not None,
        address=interval,
        marks=r["marks"],
        model=r["seconds"]["read"],
        prepare=r["seconds"]["prepare"],
        proof=r["seconds"]["proof"],
        files=r["sha256"],
        observed=answers["answer"].fingerprint,
        reading=answers["reading"].fingerprint,
    )


def ask(api, q, p, ref, release, *, photo=None):
    start = perf_counter()
    reply = api.ask(q, p, mode="passage")
    total = perf_counter() - start
    return reply, dict(verified(reply, release, ref, photo), seconds=total)


def trial(api, release):
    tokens = vocabulary()
    for name, lang, version, p, items in n.passages():
        page, layout = Print(lang).print(p)
        ink = {i for i, u in enumerate(layout) if u.ink.any()}
        photos = {k: encode(page, k) for k in ("clean", "jpeg")}
        for i, (q, key) in enumerate(items):
            target = None if key is None else [p.index(key), p.index(key) + len(key)]
            ref, data = ask(api, q, p, key, release)
            payload = ref.files
            forms = dict(
                typed=None,
                ids=(list(tokens.encode(q)), list(tokens.encode(p))),
                stream=(payload["question.eqg"], payload["source.eqg"]),
                ruled=(payload["question.png"], payload["source.png"]),
                clean=(q, photos["clean"]),
                jpeg=(q, photos["jpeg"]),
            )
            for k in CHANNELS:
                photo = photos.get(k)
                if k == "typed":
                    x, y = ref, data
                else:
                    x, y = ask(api, *forms[k], key, release, photo=photo)
                same = (
                    ref.glyphs == x.glyphs
                    and ref.text == x.text
                    and x.record["location"] == ref.record["location"]
                )
                if k in ("stream", "ruled"):
                    earlier.equivalent(x, ref)
                if target is None:
                    found = None
                elif photo is not None:
                    answer = (
                        set(crop_coverage(page.size, layout, x.record["boxes"])) & ink
                    )
                    found = bool(answer and answer == set(range(*target)) & ink)
                else:
                    found = y["address"] == target
                yield dict(
                    name=name,
                    version=version,
                    language=lang,
                    i=i,
                    method=k,
                    equal=same,
                    matched=found,
                    target=target,
                    **y,
                )
            print(name, version, i, flush=True)


def assess(rows):
    report = {}
    for way in CHANNELS:
        batch = [x for x in rows if x["method"] == way]
        pos = [x for x in batch if x["i"] != 2]
        neg = [x for x in batch if x["i"] == 2]
        assert len(pos) == 16 and len(neg) == 8
        entries = sorted({(r["name"], r["i"]) for r in pos})
        assert len(entries) == 8
        pairs = {k: [r for r in pos if (r["name"], r["i"]) == k] for k in entries}
        assert all(len(v) == 2 for v in pairs.values())
        report[way] = dict(
            questions=24,
            spelled=sum(r["spelled"] for r in pos),
            located=sum(r["matched"] for r in pos),
            both=sum(all(y["spelled"] for y in v) for v in pairs.values()),
            both_locations=sum(all(y["matched"] for y in v) for v in pairs.values()),
            caution_missing=sum(not r["high"] for r in neg),
            caution_positive=sum(not r["high"] for r in pos),
            same=sum(r["equal"] for r in batch),
            unseen=sum(not r["offered"] for r in batch),
            changed_projection=sum(r["reading"] != r["observed"] for r in batch),
            median={
                k: statistics.median(r[k] for r in batch)
                for k in ("seconds", "prepare", "model", "proof")
            },
            elapsed=sum(r["seconds"] for r in batch),
        )
    return report


def intervention(api, release):
    """Replace just one printed room number while preserving every pixel outside it."""
    a, lang, _, p, items = next(n.passages())
    assert a == "notice"
    q, key = items[0]
    original, rects = Print(lang).print(p)
    repl = p.replace("Room 207", "Room 518")
    other, second = Print(lang).print(repl)
    before, after = np.asarray(original), np.asarray(other)
    region = np.zeros(before.shape, bool)
    start = p.index("207")
    for col in (rects, second):
        for stamp in col[start : start + 3]:
            h, w = stamp.ink.shape
            region[stamp.y : stamp.y + h, stamp.x : stamp.x + w] = True
    difference = before != after
    assert difference.any() and not difference[~region].any()
    cases = []
    for page, target in ((original, key), (other, "Room 518")):
        photo = encode(page, "clean")
        x, data = ask(api, q, photo, target, release, photo=photo)
        cases.append(
            dict(source=c.digest(photo), out=data, answer=c.digest(x.text or ""))
        )
    return dict(
        changed_pixels=int(difference.sum()),
        both=all(x["out"]["spelled"] for x in cases),
        different=cases[0]["answer"] != cases[1]["answer"],
        cases=cases,
    )


def interface(api, release, root):
    logs = {}
    problems = []
    with sync_playwright() as driver:
        desktop = driver.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for index, (name, lang, version, p, items) in enumerate(n.passages()):
                if name not in ("notice", "travel", "reading"):
                    continue
                phone = name == "travel"
                tab = desktop.new_page(
                    viewport=dict(width=398, height=865)
                    if phone
                    else dict(width=1380, height=940),
                    locale="zh-CN" if lang == "zh" else "en-US",
                    accept_downloads=True,
                )
                tab.set_default_timeout(60000)
                tab.on("pageerror", lambda e: problems.append(str(e)))
                tab.on(
                    "request",
                    lambda r: None
                    if r.url.startswith((ui.ROOT, "blob:", "data:"))
                    else problems.append("external"),
                )
                tab.goto(ui.ROOT)
                tab.locator("#send:enabled").wait_for()
                if (lang == "zh") != (
                    tab.locator("html").get_attribute("lang") == "zh"
                ):
                    tab.locator("#locale").click()
                tab.locator("#action").select_option("passage")
                q, key = items[0]
                x = notes.edit(tab, p, q, False)
                details = verified(x, release, key, None)
                earlier.equivalent(x, api.ask(q, p, mode="passage"))
                earlier.equivalent(x, earlier.typed_cli(q, p, "passage"))
                item = tab.locator("#thread article").last
                item.locator("button.proof").first.scroll_into_view_if_needed()
                title = name + "-" + version
                frame = root / (title + ".png")
                ui.capture(tab, frame)
                for part in ("answer.png", "answer.eqg", "reading.eqg"):
                    with tab.expect_download() as wait:
                        item.locator(f'a[download="{part}"]').first.click()
                    assert wait.value.path().read_bytes() == x.files[part]
                logs[title] = dict(
                    phone=phone,
                    frame=c.sha(frame),
                    spelled=details["spelled"],
                    position=details["address"],
                )
                tab.close()
        finally:
            desktop.close()
    assert not problems, problems
    return logs


def main(pid, role, pin):
    assert role in ("cpu", "hybrid")
    stage = "room-" + role
    t, b = s.begin(
        stage,
        s.R / "browser.py",
        s.R / "long_notices.py",
        s.path("check"),
        s.A / "application.md",
        c.check(n.SOURCE, ENROLL),
        "ilm_client.py",
        "tools/ilm",
        "tools/ilm-read",
        "research/paired_support/browser.py",
        "research/reading_paper/browser.py",
        "research/reading_conversation/notes.py",
        "research/reading_conversation/browser.py",
        *(
            ROOT / x
            for x in (
                "passage.py",
                "notice.py",
                "room.py",
                "room.js",
                "room.css",
                "room.html",
                "runtime.py",
            )
        ),
    )
    assert s.read("check", pin)["verified"]
    assert c.read(n.SOURCE) == n.identities()
    state = server(pid, role == "cpu")
    api = ilm_client.Reader()
    features = api.capabilities()
    assert features["passage"] and bool(features["about"]["writer"]) == (role == "hybrid")
    selected = passage.RELEASE
    rows = list(trial(api, selected))
    summary = assess(rows)
    for k, v in summary.items():
        print(k, v, flush=True)
    observed = intervention(api, selected)
    with TemporaryDirectory(dir=s.W) as work:
        examples = interface(api, selected, Path(work))
        assert len(examples) == 6
        names = {}
        for k, v in examples.items():
            item = Path(work) / (k + ".png")
            basename = stage + "-" + item.name
            assert c.sha(item) == v["frame"]
            names[basename] = c.install(
                s.W / basename, lambda f: f.write(item.read_bytes())
            )
    after = server(pid, role == "cpu")
    if role == "cpu":
        assert after["memory.swap.peak"] == "0"
    ledger = stage + ".gz"
    s.finish(
        stage,
        t,
        b,
        check=pin,
        release=selected,
        counts=summary,
        editor=observed,
        examples=examples,
        files={ledger: c.rows(s.W / ledger, rows), **names},
        before=state,
        after=after,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
