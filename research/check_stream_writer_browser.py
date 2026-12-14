"""Isolate the writing interface in a temporary context on the existing project desktop."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch
from urllib.request import urlopen

import torch
from torch import nn

from radial import stream_written_desk as notebook, stream_written_page as ink
from radial.stream_folio import Glyph, Folio, png
from research import check_stream_canvas as trial
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

OUTPUT = Path("evidence/stream-v1/page-encoder/writing/browser")
LOCAL = Path(".local/stream-v1/page-encoder/writing/browser")
CODE = (
    "radial/stream_written_desk.py",
    "radial/stream_canvas_desk.py",
    "radial/stream_desk.py",
    "research/check_stream_writer_browser.py",
    "radial/desk/write.js",
    "radial/desk/write.html",
    "radial/desk/write.css",
)
REPORT = OUTPUT / "browser.json"


@contextmanager
def serve(joint, live):
    with ExitStack() as stack:
        if not live:
            # Force a drawing to exercise editing even if a real writer lifts
            # an entire answer or emits no visible mark. Never publish fixtures.
            torch.manual_seed(9217)
            tiny = ink.pen.Configuration(
                page=ink.pen.Page(depth=2, channels=16, heads=2, hidden=64, restore=32),
                depth=3,
                width=48,
                hidden=128,
                heads=3,
                pointer=32,
                groups=257,
                distance=3,
            )
            m = ink.pen.Writer(tiny).eval()
            m.choose.weight.data.zero_()
            m.choose.bias.data.zero_()
            m.choose.bias.data[ink.pen.DRAW] = 40
            test = ink.Writer(
                nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 128)).eval(),
                m,
                dict(selected=dict(weights="fixture")),
            )
            stack.enter_context(patch.object(notebook.Notebook, "pen", test))
            stack.enter_context(
                patch.object(
                    notebook.Notebook, "reader", ink.visual.Interpreter(ink.visual.Names().eval())
                )
            )
        with trial.local(joint, not live) as address:
            yield address


def inspect(p, host, where, live, joint):
    requests = []
    issues = []

    def monitor(req):
        if req.url == host + "/api/glyph" and req.method == "POST":
            requests.append(req.post_data_json)

    p.on("request", monitor)
    p.on("pageerror", lambda e: issues.append(str(e)))
    p.add_init_script(trial.ui.HOOK)
    proof = []

    def ready(wait="true"):
        trial.until(p, "(!working) && (" + wait + ")")
        assert not issues, issues[:2]

    def snap(name):
        trial.snap(p, where, name)
        proof.append(name)

    def click(k):
        return p.locator("#" + k).click()

    def receipt_of(item):
        raw = notebook.unlabelled(item)
        return notebook.flatten(raw)

    def send(mode):
        click(mode)
        ready()
        assert requests[-1]["step"] == "write" and "text" not in requests[-1]
        base = p.evaluate("response")
        assert base, p.locator("#notice").text_content()[:160]
        result = receipt_of(p.evaluate("packet()"))
        assert result.fingerprint == base["page"]["surface"] and not any(
            k in base for k in ["text", "view"]
        )
        return base, result

    def grab(k):
        raw = trial.take(p, lambda: click(k))
        ready()
        return raw

    def reports(name):
        p.goto(host + "/write?example=" + name, wait_until="load")
        ready("page.q && (page.s || !usingSource())")
        if not live:
            p.locator("#steps").select_option("24")
        if name == "qa":
            snap("before")
        info, page = send("write")
        assert info["release"] == notebook.RELEASE
        note = dict(
            ink=page.fingerprint,
            length=len(page),
            actions=len(info["trace"]),
            end=info["end"],
            time=info["seconds"],
            visit=(info["visit"] or {}).get("status"),
            input=info["asked"],
            supplied=info["source"],
        )
        snap(name + "_ink")
        if not len(page):
            return note
        wire = grab("eqg")
        assert (
            trial.canvas.loads(wire, joint) and trial.canvas.unpack(grab("html")).strip_labels() == page
        )
        assert joint.read(trial.canvas.loads(wire, joint)).cells.strip_labels() == page
        assert json.loads(grab("map"))["events"] == info["events"]
        assert grab("frame") == png(page.cells[0].original())
        click("read")
        ready("transcript!==undefined")
        read = p.evaluate("transcript")
        assert read["surface"] == page.fingerprint
        for g, c, pr in zip(page.cells, read["names"], read["probabilities"], strict=True):
            if c is None:
                assert pr is None
        code = grab("coded")
        seen = joint.read(trial.canvas.loads(code, joint)).cells.strip_labels()
        expected = Folio(
            tuple(
                g
                if c is None or (v is not None and v < 0.8)
                else joint.alphabet.spelling.cell(c).anonymous()
                for g, c, v in zip(page.cells, read["names"], read["probabilities"], strict=True)
            )
        )
        assert seen == expected
        note.update(
            eqg=sha256(wire).hexdigest(),
            projection=seen.fingerprint,
            named=sum(
                1
                for c, v in zip(read["names"], read["probabilities"], strict=True)
                if c is not None and (v is None or v >= 0.8)
            ),
        )
        snap(name + "_reading")
        return note

    examples = {}
    for name in ["trans", "story", "qa"]:
        examples[name] = reports(name)
    if examples["qa"]["length"]:
        p.set_viewport_size(dict(width=390, height=844))
        snap("mobile")
        p.set_viewport_size(dict(width=1360, height=1000))
        if not live:
            click("nib")
            box = p.locator("#zoom").bounding_box()
            p.mouse.click(box["x"] + 80, box["y"] + 80)
            ready("editing&&!transcript")
            assert p.evaluate("packet().png[0]!==pristine.page.cells[0]")
            changed = p.evaluate("packet()")
            changed_doc = grab("html")
            assert trial.canvas.unpack(changed_doc).strip_labels() == receipt_of(changed)
            click("undo")
            ready("!editing")
        # Arbitrary heterogeneous alpha and geometry, no Unicode label.
        g = Glyph(23, 19, bytes(k % 256 for k in range(23 * 19 * 4)))
        p.locator("#replace").set_input_files(
            dict(name="paper.png", mimeType="image/png", buffer=png(g.original()))
        )
        ready("editing && !transcript")
        payload = p.evaluate("prefix()")
        assert payload["events"] == [1] and receipt_of(payload) == Folio((g,))
        info, answer = send("resume")
        assert info["prior"] == 1 and answer.cells[0] == g
        assert requests[-1]["prefix"] == payload
        examples["intervention"] = dict(
            prefix=g.digest, reply=answer.fingerprint, length=len(answer), end=info["end"]
        )
        snap("injected")
    p.goto(host + "/write?lang=en&example=qa", wait_until="load")
    ready("page.q && page.s")
    p.locator(".compose details summary").click()
    p.locator("#shape").check()
    ready("page.q && page.s")
    snap("english")
    p.set_viewport_size(dict(width=375, height=812))
    snap("small_en")
    if live:
        source = Path(".local/stream-v1/open-print/interface/page.png")
        assert sha(source) == "78fcf464e68a51a7ad044b6e6f7a88b903db46e384acc60cbcbfd31b94288da5"
        p.evaluate("attaching='s'")
        p.locator("#upload").set_input_files(
            dict(name="photo.png", mimeType="image/png", buffer=source.read_bytes())
        )
        ready("page.s && el('s').hidden")
        assert requests[-1]["kind"] == "photo"
        key = p.evaluate("page.s.surface")
        info, answer = send("write")
        assert info["source"] == key
        examples["scan"] = dict(
            file=sha(source), cells=key, ink=answer.fingerprint, length=len(answer), end=info["end"]
        )
    assert not issues
    for x in requests:
        if x["step"] == "write":
            assert set(x) == {
                "op",
                "step",
                "limit",
                "prefix",
                "passage",
                "question",
                "illustrated",
                "library",
            }
            assert set(x["prefix"]) == {"png", "events"}
    return dict(frames=proof, examples=examples, requests=len(requests))


def main(mode):
    t = perf_counter()
    c = cpu()
    if mode not in ("live", "fixture"):
        raise ValueError(mode)
    live = mode == "live"
    if live:
        assert notebook.RELEASE and ink.release(notebook.RELEASE) and not REPORT.exists()
    folder = LOCAL / mode
    folder.mkdir(parents=True, exist_ok=True)
    _, joint = trial.language()
    with serve(joint, live) as url:
        for item in ("/write", "/write.js", "/write.css"):
            with urlopen(url + item, timeout=5) as f:
                assert f.read() == trial.desk.UI[item][1].read_bytes()
        with trial.background() as p:
            observed = inspect(p, url, folder, live, joint)
    print(mode, observed["requests"], observed["frames"], flush=True)
    if live:
        write(
            REPORT,
            dict(
                binding=notebook.RELEASE,
                files={k: sha(k) for k in CODE},
                verified=observed,
                cost=receipt(c, t),
            ),
        )
        print(sha(REPORT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
