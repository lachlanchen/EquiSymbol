"""Replay an actual typeset page from the live bilingual desk."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys
from playwright.sync_api import sync_playwright

from radial.read_lines import Reader, PIN
from radial.stream_exchange import loads
from radial.stream_edges import Edges
from radial.stream_intermediate import open_observations
from research import check_stream_reading_desk as previous
from research.check_stream_reading_desk import data, digest, wait, check_file, recover, ui
from research.stream_reply_roster import reading
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

HOME = Path("evidence/stream-v1/flow")
OUTPUT = HOME / "browser"
SITE = ui.URL + "/read?example=paper"
QA = [
    ("en", "What does the camera keep?"),
    ("zh", "有些字没有什么？"),
]
SOURCE_FILES = [
    "radial/stream_desk.py",
    "radial/stream_reading_desk.py",
    "radial/desk/reading.js",
    "radial/desk/reading.html",
    "radial/desk/reading.css",
    "radial/read_lines.py",
    "radial/stream_page_reading.py",
    "radial/stream_flow.py",
    "research/check_stream_reading_desk.py",
]


def export(pg, name):
    pg.evaluate("window.saved=null")
    pg.locator('button[title="' + name + '"]').click()
    key, raw = pg.evaluate("window.saved")
    assert key == name
    return bytes(raw)


def box(pg, state, at):
    area = pg.locator("#boxLayer")
    rect = state["capture"]["items"][at]["box"]
    w, h = state["plane"]["size"]
    left, t, r, b = rect
    dims = area.bounding_box()
    area.click(
        position={"x": (left + r) * 0.5 * dims["width"] / w, "y": (t + b) * 0.5 * dims["height"] / h}
    )
    assert pg.locator('[aria-pressed="true"][data-pos]').get_attribute("data-pos") == str(at)
    assert pg.locator("#boxMark").get_attribute("x") == str(left)
    assert pg.locator("#spelling .pinned").get_attribute("data-cell") == str(at)


class Session:
    def __init__(self, page, fit, folder):
        self.pg = page
        self.work = folder
        self.reader = Reader.load()
        self.check = previous.Check(page, fit, folder)
        self.events = []
        self.photo = None

    def action(self, key, trigger, *, new_source=False):
        pg = self.pg
        with pg.expect_response(ui.URL + "/api/glyph") as event:
            trigger()
        res = event.value
        request = res.request.post_data_json
        rows = [json.loads(v) for v in res.body().splitlines()]
        assert (
            res.ok and rows and rows[0]["event"] == "glyphs" and all(v["event"] != "error" for v in rows)
        ), str(rows[-1])[:170]
        wait(pg)
        assert set(request["input"]) == {"image"}
        pic = data(request["input"]["image"])
        if new_source:
            self.photo = pic
        assert pic == self.photo
        state = rows[0]["details"]
        flow = state["layout"]
        assert flow["weights"] == PIN and state["policy"] == request["read"]
        assert len(flow["positions"]) + len(flow["omitted"]) == state["capture"]["cells"]
        assert pg.locator("#spelling").text_content() == "".join(c or "" for c in flow["characters"])
        assert pg.locator("#spelling .unknown img").count() == len(flow["image_only"])
        join = self.reader.joint
        p = join.read(loads(data(flow["eqg"]), join)).cells
        source = join.read(loads(data(state["capture"]["eqg"]), join)).cells
        assert state["used"] == p.fingerprint and state["capture"]["fingerprint"] == source.fingerprint
        for g, read_as, i in zip(p.cells, flow["characters"], flow["positions"], strict=True):
            if read_as is None:
                assert g.anonymous() == source.cells[i].anonymous()
            else:
                assert g.text == read_as
        row = dict(
            test=key,
            photo=digest(pic),
            source=source.fingerprint,
            original=len(source),
            view=p.fingerprint,
            cells=len(p),
            omitted=flow["omitted"],
            open=len(flow["image_only"]),
            threshold=state["threshold"],
            method=flow["method"],
            matrix=state["matrix"],
            changes=state["changed"],
            seconds=rows[0]["seconds"],
        )
        self.events.append(row)
        if request["task"] == "select":
            assert len(rows) == 2
            choice = rows[-1]["data"]
            edge, errors = Edges.receive(data(choice["edges"]))
            assert not any(errors)
            indices = flow["positions"][edge.left : edge.left + edge.length]
            assert indices == choice["original_positions"]
            result = check_file(pg, join, "answer", choice["answer"])
            assert result.strip_labels() == source.take(indices).strip_labels()
            row.update(
                route="select", positions=indices, answer=result.fingerprint, proposal=choice["spelling"]
            )
        if request["task"].startswith("answer-"):
            out = self.check.inspect(key, rows)
            lang = request["task"][-2:]
            text = reading(p.project(), request["question"], lang)
            dec = self.check.decoder
            prompt = [
                previous.START,
                previous.USER,
                *dec.codec.encode(text),
                previous.END,
                previous.ASSISTANT,
            ]
            generated = dec.generate(prompt, limit=48, wire=True)
            assert out["dropped"] == 0 and out["route"] == "native"
            assert (
                list(generated.ids) == out["feedback"]
                and generated.text == out["spelling"]
                and generated.stop == out["stop"]
            )
            row.update(
                route=out["route"],
                text=out["spelling"],
                stop=out["stop"],
                question=request["question"],
                evidence=out["before"]["fingerprint"],
                reply=out["answer"]["fingerprint"],
                steps=len(generated.ids),
            )
        print(key, row["cells"], row["open"], flush=True)
        return state

    def downloads(self, first):
        pg = self.pg
        j = self.reader.joint
        src = check_file(pg, j, "source", first["capture"])
        layer = first["layout"]
        record = json.loads(export(pg, "reading.json"))
        assert all(record[k] == v for k, v in layer.items() if k != "eqg")
        assert record["rectangles"] == [q["box"] for q in first["capture"]["items"]]
        recover(pg, "reading.eqg", data(layer["eqg"]))
        raw = recover(pg, "source.eqr", data(first["observation"]))
        actual = open_observations(src, self.check.camera.digest, raw)
        (fresh,) = self.check.camera.observe([src])
        assert (actual == fresh).all() and digest(raw) == first["matrix"]
        camera, message = self.reader.read(self.photo, method="learned")
        files, cli = self.reader.archive(camera, message)
        assert cli["original"] == src.fingerprint and cli["text"] == layer["text"]
        assert cli["positions"] == layer["positions"]
        assert files["original.eqg"] == data(first["capture"]["eqg"]) and files["reading.eqg"] == data(
            layer["eqg"]
        )
        return dict(
            files=cli["files"],
            confidence=record["threshold"],
            positions=len(record["positions"]),
            input=digest(self.photo),
        )

    def run(self):
        pg = self.pg
        first = self.action("bilingual", lambda: pg.goto(SITE), new_source=True)
        assert first["layout"]["method"] == "learned"
        (self.work / "page.png").write_bytes(self.photo)
        typed = pg.locator("#typed").input_value()
        row = first["layout"]
        demo = dict(
            original=typed,
            observed=row["latent"],
            reconstructed=row["text"],
            identical=typed == row["text"],
        )
        demo.update(self.downloads(first))
        at = row["positions"][-8]
        pg.evaluate("window.scrollTo(0,0)")
        box(pg, first, at)
        previous.snap(pg, self.work / "page-view.png", (1340, 964))
        previous.snap(pg, self.work / "phone.png", (408, 852))
        pg.locator("#locale").click()
        pg.locator('#spelling [data-cell="0"]').click()
        assert pg.locator("#boxMark").get_attribute("x") == str(first["capture"]["items"][0]["box"][0])
        previous.snap(pg, self.work / "page-view-en.png", (1340, 964))
        pg.locator("#edit > summary").click()
        pg.locator("#from").fill("2")
        edit = self.action("alter", pg.locator("#replace").click)
        assert (
            edit["changed"] == [0]
            and edit["used"] != first["used"]
            and edit["capture"] == first["capture"]
        )
        assert edit["layout"]["text"] != row["text"]
        back = self.action("revert", pg.locator("#revert").click)
        assert back == first

        def slide(value):
            pg.locator("#lineMinimum").evaluate(
                """(el,v)=>{el.value=v; for(const name of ['input','change'])el.dispatchEvent(new Event(name));}""",
                value,
            )

        hidden = self.action("image-only", lambda: slide(100))
        assert hidden["layout"]["image_only"] and hidden["capture"] == first["capture"]
        previous.snap(pg, self.work / "unread.png", (1340, 964))
        assert first == self.action("restore", lambda: slide(0))
        raw = self.action("preserve-lines", lambda: pg.locator("#rule").select_option("camera"))
        assert raw["capture"] == first["capture"] and raw["layout"]["text"] == row["latent"]
        assert first == self.action("reflow", lambda: pg.locator("#rule").select_option("lines"))
        for lang, q in QA:
            pg.locator("#task").select_option("answer-" + lang)
            pg.locator("#question").fill(q)
            assert first == self.action("question-" + lang, pg.locator("#run").click)
            pg.locator("#task").select_option("select")
            assert first == self.action("select-" + lang, pg.locator("#run").click)
        pg.locator("#backPaper").click()
        assert pg.locator("#typed").input_value() == typed
        pg.locator("#typed").fill(typed.replace("camera", "device").replace("每", "各"))
        last = self.action("new-ink", pg.locator("#paintPaper").click, new_source=True)
        assert (
            last["capture"]["fingerprint"] != first["capture"]["fingerprint"]
            and last["used"] != first["used"]
        )
        return dict(
            cases=self.events,
            demo=demo,
            generated=self.check.results,
            location=at,
            language=self.check.net,
        )


def main(fit, earlier, install):
    u = cpu()
    start = perf_counter()
    if not __debug__ or OUTPUT.exists() or sha(previous.OUT / "result.json") != earlier:
        raise ValueError("Original review required")
    report = HOME / "deployment-print.json"
    if sha(report) != install or read(report)["camera"] != "print":
        raise ValueError("Print check required")
    with TemporaryDirectory(dir=HOME) as tmp, sync_playwright() as pw:
        dest = Path(tmp)
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        ctx = browser.new_context(accept_downloads=False, viewport=dict(width=1340, height=964))
        page = ctx.new_page()
        errors = []
        try:
            page.set_default_timeout(36000)
            page.on("pageerror", lambda e: errors.append(str(e)[:200]))
            page.add_init_script(ui.HOOK)
            live = page.request.get(ui.URL + "/api/model").json()["desk"]["extensions"]
            assert live["reading_layer"]["code"] == fit
            result = Session(page, fit, dest).run()
            assert not errors, errors
        finally:
            ctx.close()
        result.update(
            earlier=earlier,
            reader=fit,
            deployment=install,
            files={k: sha(k) for k in SOURCE_FILES},
            images={k.name: sha(k) for k in sorted(dest.glob("*.png"))},
            script=sha(__file__),
            client=receipt(u, start),
        )
        write(dest / "result.json", result)
        dest.rename(OUTPUT)
    print(sha(OUTPUT / "result.json"), len(result["cases"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
