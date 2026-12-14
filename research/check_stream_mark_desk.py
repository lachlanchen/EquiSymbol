"""Inspect and move unencoded shapes in the real browser. Publish no lookup pixels."""

from __future__ import annotations
from contextlib import ExitStack
import sys
from time import perf_counter
from unittest.mock import patch
from urllib.request import urlopen
from hashlib import sha256
import numpy as np
import torch
from PIL import Image

from radial import stream_mark_desk as detail, stream_canvas_desk as io, stream_written_desk as note
from radial.stream_exchange import loads
from radial.stream_ink_sheet import unpack
from radial.stream_sign_index import PictureIndex
from radial.stream_folio import png, Folio
from research import check_stream_writer_browser as review, check_stream_printed_fill as samples
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha

SOURCES = list(
    dict.fromkeys(
        [
            *review.CODE,
            "radial/stream_mark_desk.py",
            "radial/stream_sign_volume.py",
            "radial/stream_sign_index.py",
            "research/check_stream_mark_desk.py",
        ]
    )
)
OUTPUT = review.OUTPUT / "marks" / "browser.json"


def fixture(*a, pictures_only=False):
    # The diagram below is created for an isolated interface test only.
    class Eye:
        def see(self, x):
            z = torch.zeros(1, 128)
            z[0, 1] = 1
            return z, torch.tensor([[15.0, 1.0, 1.0, 1.0]])

    keys = np.eye(128)[:3]
    return detail.Volume(
        Eye(),
        PictureIndex(keys, [1, 1, 1]),
        None if pictures_only else keys,
        () if pictures_only else "比画例",
        lambda i: png(samples.marks().original().transpose(Image.Transpose.FLIP_TOP_BOTTOM)),
        dict(image=None, letter=None),
    )


def check(p, url, place, live, joint):
    trial = review.trial
    requests = []
    errors = []
    p.add_init_script(trial.ui.HOOK)
    p.on("pageerror", lambda e: errors.append(str(e)))

    def capture(r):
        if r.method == "POST" and r.url == url + "/api/glyph":
            requests.append(r.post_data_json)

    p.on("request", capture)

    def wait(expr):
        trial.until(p, "!working && (" + expr + ")")
        assert not errors, errors[:2]

    def open_cell(expr):
        p.locator(expr).click()
        wait("lightbox.open && picture?.items.length && !picture.busy")
        assert p.locator("#markError").is_hidden()

    def download(btn):
        return trial.take(p, lambda: p.locator("#" + btn).click())

    def assert_mark(g):
        wait("picture?.items[picture.slot] && !picture.busy")
        assert p.evaluate("nowInk().digest") == g.digest
        assert download("saveInk") == png(g.original())
        assert unpack(download("saveSheet")) == Folio((g,))
        wire = download("saveCarrier")
        assert joint.read(loads(wire, joint)).cells.strip_labels() == Folio((g,))
        return sha256(wire).hexdigest()

    def screen(k):
        p.evaluate("document.fonts.ready.then(()=>Promise.all([...document.images].map(i=>i.decode())))")
        assert p.evaluate(
            "lightbox.clientWidth>=lightbox.scrollWidth && innerWidth>=document.documentElement.scrollWidth"
        )
        p.screenshot(path=place / (k + ".png"), animations="disabled")

    photos = not live or bool(detail.VERIFIED)
    g = samples.marks()
    results = {}
    for lang, width, height in [("zh", 1340, 948), ("en", 390, 790)]:
        p.set_viewport_size(dict(width=width, height=height))
        p.goto(url + "/write?example=qa&lang=" + lang, wait_until="load")
        wait("page.q && page.s")
        initial = io.receive(p.evaluate("page.q.frames"))
        open_cell("#qInk img:first-child")
        assert_mark(initial.cells[0])
        p.keyboard.press("ArrowRight")
        wait("picture?.j===1 && !picture.busy")
        assert_mark(initial.cells[1])
        p.keyboard.press("Escape")
        wait("!lightbox.open")
        with p.expect_file_chooser() as choice:
            p.locator("#q").focus()
            p.locator("#q").evaluate("el=>el.setSelectionRange(0,0)")
            p.locator("details:has(#format) > summary").click()
            p.select_option("#format", "drawing")
            p.locator("#qInsert").click()
        choice.value.set_files(dict(name="mark.png", mimeType="image/png", buffer=png(g.original())))
        wait("page.q&&runs.q.length===1")
        assert io.receive(p.evaluate("page.q.frames")).cells == (g, *initial.cells)
        open_cell("#qInk img:first-child")
        pin = assert_mark(g)
        screen(lang + "-input")
        examples = {}
        if photos:
            p.locator("#matchMark").click()
            wait("picture?.items.length===2&&!picture.busy")
            assert p.evaluate("picture.slot===0")
            p.locator("#nearMark").click()
            example = io.receive(p.evaluate("nowInk().page.frames")).cells[0]
            assert_mark(example)
            examples["ink"] = example.digest
            p.locator("#guessMark").click()
            wait("!el('letterNote').hidden&&!picture.busy")
            assert p.locator("#scoredLabels span").count() >= 1
            screen(lang + "-comparison")
            p.locator("#originalMark").click()
            assert_mark(g)
        else:
            assert p.locator("#probes").is_hidden()
        p.locator("#addMark").click()
        wait("!lightbox.open && page.q && runs.q.length===2")
        check = io.receive(p.evaluate("page.q.frames"))
        assert check.cells == (g, *initial.cells, g)
        p.goto(url + "/write?example=qa&lang=" + lang, wait_until="load")
        wait("page.q && page.s")
        p.locator("#write").click()
        wait("response && response.page.cells.length")
        first = io.receive(p.evaluate("response.page.frames")).cells[0]
        open_cell("#seeMark")
        assert_mark(first)
        p.locator("#doneMark").click()
        wait("!lightbox.open")
        open_cell("#sInk img:first-child")
        ref = io.receive(p.evaluate("page.s.frames")).cells[0]
        p.locator("#attachMark").click()
        wait("!lightbox.open && editing")
        assert download("frame") == png(ref.original())
        results[lang] = dict(
            positions=len(check),
            ink=g.digest,
            wire=pin,
            inserted=check.fingerprint,
            answer=first.digest,
            changed=ref.digest,
            **dict(example=examples),
        )
    cells = [r for r in requests if r.get("step") == "mark"]
    assert len(cells) >= 20 and all(set(r) == {"op", "step", "view", "png"} for r in cells)
    return dict(requests=len(requests), cell_requests=len(cells), views=results, examples=photos)


def main(mode):
    t = perf_counter()
    cg = cpu()
    if mode not in ("live", "fixture"):
        raise ValueError("mode")
    live = mode == "live"
    if live:
        assert not OUTPUT.exists() and note.RELEASE and sha(review.REPORT)
    folder = review.LOCAL / ("marks-" + mode)
    folder.mkdir(parents=True, exist_ok=True)
    code = {k: sha(k) for k in SOURCES}
    _, joint = review.trial.language()
    with ExitStack() as stack:
        if not live:
            stack.enter_context(patch.object(detail.Volume, "load", fixture))
            stack.enter_context(patch.object(detail, "local_index", lambda: "test"))
        with review.serve(joint, live) as url, review.trial.background() as p:
            for suffix in ("/write", "/write.css", "/write.js"):
                with urlopen(url + suffix, timeout=10) as response:
                    assert response.read() == review.trial.desk.UI[suffix][1].read_bytes()
            try:
                report = check(p, url, folder, live, joint)
            except BaseException:
                print(
                    p.evaluate(
                        "[el('notice')?.textContent,el('markError')?.textContent,el('state')?.textContent]"
                    )
                )
                p.screenshot(path=folder / "failure.png")
                raise
    assert code == {k: sha(k) for k in SOURCES}
    proof = dict(details=report, bindings=code, seconds=perf_counter() - t, mode=mode)
    if live:
        proof.update(
            writer=note.RELEASE,
            comparison=detail.VERIFIED or None,
            prior=sha(review.REPORT),
            images={k.name: sha(k) for k in sorted(folder.glob("*.png")) if k.name != "failure.png"},
            cost=receipt(cg, t),
        )
        write(OUTPUT, proof)
    print(mode, report["requests"], report["cell_requests"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
