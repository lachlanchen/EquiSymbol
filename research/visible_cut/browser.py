"""Make the reader answer an edited notice, then follow the original ink."""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from playwright.sync_api import sync_playwright
import ilm_client
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reading
from equisymbol.document_eye import runtime
from equisymbol.reading_on import lens
from radial.ilm.tokens import vocabulary, lexicon
from radial.stream_folio import Folio, Glyph
from research.reading_conversation import browser as ui, notes, integration
from research.reading_navigation.browser import save
from research.reading_paper.browser import server
from .study import c, start, finish, file, read, R, E

Q = "校车什么时候出发？"
VALUES = ("下午四时", "早上七时")
SITE = Path("equisymbol/document_eye")


def submit(api, q, doc):
    return api.ask(q, doc, mode="highlight")


def cli(text):
    with TemporaryDirectory() as tmp:
        dst = Path(tmp) / "out"
        proc = subprocess.run(
            [
                integration.EXECUTABLE,
                Q,
                "--passage",
                text,
                "--mode",
                "highlight",
                "--out",
                str(dst),
            ],
            capture_output=True,
            timeout=180,
        )
        assert not proc.returncode, proc.stderr[:230]
        return integration.saved(dst)


def verify(reply):
    r = reply.record
    assert r["mode"] == "highlight" and reply.complete and reply.stop == "interval"
    tapes = {}
    for name in ("source", "question", "answer"):
        field = reply.files[name + ".eqg"]
        marks = reading.opaque(field)
        coords = r["positions"] if name == "answer" else r["fields"][name]["boxes"]
        runtime.verify(field, reply.files[name + ".png"], coords, marks)
        tapes[name] = marks.cells
    l, h = r["location"]["answer"]
    assert tapes["source"][l:h] == tapes["answer"]
    assert r["boxes"] == r["fields"]["source"]["boxes"][l:h]
    if reply.text is not None:
        assert tuple(map(lens.paint, reply.text)) == tapes["answer"]
    return tapes


def unseen(api, base, first, dst):
    # Supply the original visible time in unregistered, one-pixel tinted cells.
    # Addresses are known from the test source. The model must choose its own.
    contents = list(base["source"])
    locations = first.record["location"]["answer"]
    flagged = set()
    for i in range(*locations):
        a = contents[i].original()
        a.putpixel((0, 0), (91, 76, 33, 93))
        contents[i] = Glyph.from_image(a)
        flagged.add(i)
    stream = Carrier.make(lexicon(), Folio(tuple(contents)))
    unknown = {k for k, _ in stream.unidentified}
    assert flagged and flagged <= unknown
    edited = submit(api, first.files["question.eqg"], stream.payload)
    check = verify(edited)
    assert tuple(contents) == check["source"] and edited.text is None
    same = edited.record["location"]["answer"] == locations
    if same:
        assert check["answer"] != base["answer"]
    (dst / "unlabelled-source.eqg").write_bytes(stream.payload)
    (dst / "unlabelled-answer.eqg").write_bytes(edited.glyphs)
    (dst / "unlabelled-answer.png").write_bytes(edited.picture)
    return dict(
        tinted=sorted(flagged),
        unidentified=sorted(unknown),
        same=same,
        location=edited.record["location"],
        hashes=edited.record["sha256"],
    )


def trial(api, tab, directory, index):
    expected = VALUES[index]
    body = "学校公告：校车每天" + expected + "从东门出发，到市中心车站。"
    first = notes.edit(tab, body, Q, bool(index))
    save(tab, first, directory)
    ref = verify(first)
    assert ref["source"] == tuple(map(lens.paint, body)) and ref["question"] == tuple(
        map(lens.paint, Q)
    )
    ids = vocabulary()
    methods = dict(
        paste=first,
        plain=submit(api, Q, body),
        ids=submit(api, list(ids.encode(Q)), list(ids.encode(body))),
        command=cli(body),
        stream=submit(api, first.files["question.eqg"], first.files["source.eqg"]),
        photo=submit(api, first.files["question.png"], first.files["source.png"]),
    )
    observed = {}
    for name, reply in methods.items():
        data = verify(reply)
        if name in ("stream", "photo"):
            assert reply.text is None
        observed[name] = dict(
            spelling=reply.text,
            interval=reply.record["location"],
            fields={k: data[k] == ref[k] for k in ref},
            files=reply.record["sha256"],
            same=first.glyphs == reply.glyphs and first.picture == reply.picture,
            seconds=reply.seconds,
        )
    redraw = unseen(api, ref, first, directory)
    back = submit(api, first.glyphs, body)
    assert verify(back)["question"] == ref["answer"]
    try:
        submit(api, Q, first.files["source.eqg"][:-19])
    except (ilm_client.ReadingError, ValueError):
        pass
    else:
        raise AssertionError("Truncated stream accepted")
    return dict(
        expected=expected,
        observed=first.text,
        exact=first.text == expected,
        methods=observed,
        unlabelled=redraw,
        truncation_refused=True,
        reentered=back.record["sha256"],
        samples={p.name: c.sha(p) for p in directory.iterdir()},
    )


def main(pid, role, pin):
    assert role in ("cpu", "hybrid")
    cpu = role == "cpu"
    before = server(pid, cpu)
    t, b = start(
        role,
        R / "browser.py",
        file("result"),
        "tools/ilm",
        "tools/ilm-read",
        "ilm_client.py",
        "research/reading_paper/browser.py",
        "research/reading_navigation/browser.py",
        *[
            Path("research/reading_conversation") / (k + ".py")
            for k in ("integration", "browser", "notes")
        ],
        *[
            SITE / k
            for k in (
                "highlight.py",
                "room.py",
                "room.html",
                "room.css",
                "room.js",
                "runtime.py",
            )
        ],
    )
    doc = read("result", pin)
    assert doc["available"] and doc["verified"]
    api = ilm_client.Reader()
    info = api.capabilities()
    assert info["highlight"] and bool(info["about"]["writer"]) != cpu
    cases = {}
    with TemporaryDirectory() as tmp, sync_playwright() as driver:
        work = Path(tmp)
        desktop = driver.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        issues = []
        try:
            tab = desktop.new_page(
                viewport=dict(width=1380, height=940),
                locale="en-US",
                accept_downloads=True,
            )
            tab.on("pageerror", lambda e: issues.append(str(e)))
            tab.on(
                "request",
                lambda r: None
                if r.url.startswith((ui.ROOT, "blob:", "data:"))
                else issues.append("external"),
            )
            assert tab.goto(ui.ROOT).ok
            tab.locator("#send:enabled").wait_for()
            tab.locator("#action").select_option("highlight")
            for i, key in enumerate(("before", "after")):
                folder = work / key
                folder.mkdir()
                cases[key] = trial(api, tab, folder, i)
                print(key, cases[key]["observed"], flush=True)
            assert not issues, issues
            tab.close()
        finally:
            desktop.close()
        for key, v in cases.items():
            for name, digest in v["samples"].items():
                filedata = c.check(work / key / name, digest).read_bytes()
                dst = E / (role + "-samples") / key / name
                if dst.exists():
                    c.check(dst, digest)
                else:
                    c.install(dst, lambda f: f.write(filedata))
    finish(
        role,
        t,
        b,
        before=before,
        after=server(pid, cpu),
        result=pin,
        examples=cases,
        direct=all(
            v["methods"][k]["same"]
            for v in cases.values()
            for k in ("plain", "command", "ids", "stream")
        ),
        pictures=all(v["methods"]["photo"]["same"] for v in cases.values()),
        exact=all(v["exact"] for v in cases.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
