"""Drive the real web desk through Chromium. No model calls outside the UI."""

from __future__ import annotations

from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import layout, exchange, ink
from research.sight import examples
from . import common as c, responses


def image(blob):
    return ink.visual_hash(ink.photo(blob))


def unpack(blob):
    with ZipFile(BytesIO(blob)) as z:
        files = {name: z.read(name) for name in z.namelist()}
        assert len(files) == len(z.namelist())
    record = json.loads(files.pop("reply.json"))
    assert {k: c.digest(b) for k, b in files.items()} == record["files"]
    return record, files


def verify_picture(row, assets, key, expected):
    original = row[key]
    if "typed" in original:
        assert expected == original["typed"]
        return
    got = original["image"]
    assert got == image(assets[key + "/image.png"])
    if expected is not None:
        assert got == ink.visual_hash(ink.snapshot(expected))
    if "detected" in original:
        page = layout.Page.unpack(
            {
                k: assets[key + "/" + k]
                for k in ("positions.json", "words.eqg", "paper.png")
            }
        )
        assert (
            len(page.words) == original["detected"]
            and ink.visual_hash(page.render()) == got
        )
    elif "supplied" in original:
        packet = Carrier.receive(lexicon(), assets[key + "/input.eqg"])
        assert not packet.corrections and len(packet.ink) == original["supplied"]
        assert ink.visual_hash(ink.snapshot(packet.ink)) == got
    else:
        raise ValueError("No corresponding positioned layer or visual stream")


def check(events, blob, page, question, limit=192):
    record, assets = unpack(blob)
    verify_picture(record, assets, "page", page)
    verify_picture(record, assets, "question", question)
    assert not record["edited"]
    sent = events[-1]["answer"]
    assert (
        events[-1]["event"] == "done" and sent["complete"] == record["answer"]["valid"]
    )
    req = record["answer"]
    names = {
        c.digest(assets[k + ".eqg"]) + ".eqg": assets[k + ".eqg"]
        for k in ("marks", "answer")
    }

    class Packets:
        def read(self, name):
            return names[name]

    key = dict(
        record=req,
        limit=limit,
        marks=c.digest(assets["marks.eqg"]),
        packet=c.digest(assets["answer.eqg"]),
    )
    seen = set()
    result = responses.replay(Packets(), key, seen)
    assert len(seen) == len(names)
    assert result.displayed.payload == assets["answer.eqg"]
    assert (
        b64decode(sent["joined"])
        == exchange.preview(result.displayed.ink)
        == assets["answer.png"]
    )
    assert b64decode(sent["raw"]) == exchange.preview(result.raw) == assets["marks.png"]
    assert (
        sent["fingerprint"] == req["visible"]
        and sent["text"] == req["text"]
        and sent["stop"] == req["stop"]
    )
    for i, (event, stroke) in enumerate(
        zip(events[:-1], result.decisions, strict=True)
    ):
        assert event["event"] == "mark" and event["index"] == i
        assert (
            event["count"] == len(stroke.surface)
            and event["boundary"] == stroke.boundary
            and event["ties"] == stroke.ties
        )
        if event["count"]:
            assert b64decode(event["ink"]) == exchange.preview(stroke.surface)
        else:
            assert event["ink"] is None
    return record, assets


class Browser:
    def __init__(self, browser, port, folder, events):
        self.events = events
        self.base = f"http://127.0.0.1:{port}/"
        self.page = browser.new_page(
            viewport=dict(width=1392, height=1024), accept_downloads=True
        )
        self.page.set_default_timeout(180_000)
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on(
            "console",
            lambda msg: self.errors.append(msg.text) if msg.type == "error" else None,
        )
        self.folder = Path(folder)
        self.files = {}
        self.screens = {}

    def ready(self):
        self.page.wait_for_function(
            "()=>!document.querySelector('#ask').disabled || !document.querySelector('#error').hidden"
        )
        assert self.loc("error").is_hidden(), self.loc("error").inner_text()
        assert self.page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not self.errors, self.errors

    def loc(self, key):
        return self.page.locator("#" + key)

    def visit(self, key, lang, *, phone=False):
        self.page.set_viewport_size(
            dict(width=390 if phone else 1392, height=932 if phone else 1024)
        )
        self.page.goto(self.base + f"?lang={lang}&sample={key}")
        self.ready()

    def tap(self, key):
        self.loc(key).click()
        self.ready()

    def capture(self, key):
        self.page.evaluate(
            "async()=>{await document.fonts.ready;await Promise.all([...document.images].filter(x=>x.src&&x.clientWidth).map(x=>x.decode()))}"
        )
        blob = self.page.screenshot(full_page=True, animations="disabled")
        self.screens[key] = self.store(key + ".png", blob)

    def store(self, name, raw):
        assert name not in self.files
        with (self.folder / name).open("xb") as out:
            out.write(raw)
        self.files[name] = c.digest(raw)
        return self.files[name]

    def click(self, key):
        start = perf_counter()
        self.events.clear()
        with self.page.expect_response(
            lambda r: r.url == self.base + "turn"
            and r.request.post_data_json["op"] == key
        ) as res:
            self.tap(key)
        reply = res.value
        data = [x for x in self.events if not x.get("closed")]
        assert data[-1]["event"] == "done" and reply.status == 200
        return data, perf_counter() - start, reply.request.post_data_json

    def fetch(self, key):
        assert self.loc(key).is_visible(), key
        with self.page.expect_download() as item:
            self.tap(key)
        return Path(item.value.path()).read_bytes()

    def submit(self, key, source, question, *, follow=False):
        if self.loc("follow").is_visible():
            self.loc("follow").set_checked(follow)
        events, elapsed, msg = self.click("ask")
        assert msg["op"] == "ask" and msg["follow"] == follow
        if isinstance(question, bytes):
            assert (
                msg["question"]["kind"] == "image"
                and b64decode(msg["question"]["value"]) == question
            )
        raw = self.fetch("saveAll")
        record, assets = check(events, raw, source, question, msg["limit"])
        last = record["answer"]
        streamed = events[-1]["answer"]
        assert record["follow"] == follow
        if follow:
            assert (
                record["reused"]
                and record.get("history", {}).get("prefix") == record["reused"]
            )
        if last["text"] and last["text"].strip():
            assert self.loc("reading").text_content() == last["text"]
        assert self.loc("strokes img").count() == sum(
            bool(x["ink"]) for x in events[:-1]
        )
        assert (
            self.fetch("saveAnswer") == assets["answer.eqg"]
            and self.fetch("savePng") == assets["answer.png"]
        )
        assert (
            self.loc("joined").get_attribute("src")
            == "data:image/png;base64," + streamed["joined"]
        )
        digest = self.store(key + ".zip", raw)
        return dict(
            key=key,
            file=digest,
            text=last["text"],
            stop=last["stop"],
            closed=last["valid"],
            steps=streamed["steps"],
            marks=last["size"],
            ink=last["visible"],
            page=record["page"]["image"],
            question=record["question"].get("image"),
            request=msg["question"]["kind"],
            direct=msg["typed"],
            turn=record["turn"],
            reused=record["reused"],
            wall_s=elapsed,
            stream_s=streamed["stream_s"],
            first_s=streamed["first_s"],
        ), assets

    def forms(self, processor):
        data = []
        self.visit("none", "zh")
        page, ask, content, _ = examples.sources("train", 0, 0)

        def upload(key, value, kind):
            self.loc(key).set_input_files(
                dict(
                    name="example." + kind,
                    mimeType={"png": "image/png", "jpg": "image/jpeg"}.get(
                        kind, "application/octet-stream"
                    ),
                    buffer=value,
                )
            )
            self.ready()

        upload("pageFile", page, "png")
        self.loc("picture").wait_for(state="visible")
        upload("questionFile", ask, "jpg")
        self.loc("questionPicture").wait_for(state="visible")
        first, files = self.submit("uploaded", page, ask)
        data.append(first)
        if first["closed"]:
            self.tap("detach")
            self.loc("question").fill(examples.NOTES["train"][2][1])
            follow, _ = self.submit(
                "conversation", page, examples.NOTES["train"][2][1], follow=True
            )
            data.append(follow)
        if self.loc("detach").is_visible():
            self.tap("detach")
        for direct in (True, False):
            self.loc("question").fill(content)
            self.loc("direct").set_checked(direct)
            rec, files = self.submit("typed" if direct else "printed", page, content)
            assert rec["direct"] == direct
            data.append(rec)
        assert files.get("question/input.eqg")
        raw_text = files["question/input.eqg"]
        for kind, blob in [
            (
                "json",
                c.orjson.dumps(
                    dict(
                        vocabulary="qwen",
                        ids=processor.tokenizer.encode(
                            content, add_special_tokens=False
                        ),
                    )
                ),
            ),
            ("eqg", raw_text),
        ]:
            upload("questionFile", blob, kind)
            self.loc("questionLabel").wait_for(state="visible")
            rec, files = self.submit(kind, page, content)
            assert (
                rec["request"] == {"json": "tokens", "eqg": "glyphs"}[kind]
                and files["question/input.eqg"] == raw_text
            )
            data.append(rec)
        if rec["marks"]:
            self.tap("reuse")
            assert self.fetch("getPage") == files["answer.eqg"]
        return data, bool(rec["marks"])

    def notes(self):
        """Two images throughout. Switching questions does not use previous answers."""
        rows = []
        for key in ("train", "parcel", "calendar", "umbrella"):
            self.visit(key, examples.NOTES[key][0])
            for version in (0, 1):
                if version:
                    self.tap("flip")
                    self.tap("otherQ")
                for j in (0, 1):
                    narrow = key == "umbrella" and version == 1 and j == 1
                    if j:
                        self.tap("otherQ")
                    if narrow:
                        self.page.set_viewport_size(dict(width=390, height=920))
                    page, question, _, gold = examples.sources(key, version, j)
                    rec, _ = self.submit(f"{key}-{version}-{j}", page, question)
                    text = rec["text"] or ""
                    stopped = rec["closed"]

                    def compact(s):
                        return "".join(s.split())

                    rec.update(
                        note=key,
                        version=version,
                        q=j,
                        expected=gold,
                        exact=stopped and text == gold,
                        compact=stopped and compact(text) == compact(gold),
                        occurs=stopped and gold in text,
                    )
                    rows.append(rec)
                    if key == "train" and not j:
                        self.capture("rail-" + str(version))
                    if not rec["exact"] and "miss" not in self.screens:
                        self.capture("miss")
                    if narrow:
                        self.capture("narrow")
        return rows

    def books(self):
        rows = []
        discussed = False
        for key in ("ox", "nautical"):
            for lang in ("zh", "en"):
                self.visit(key, lang)
                source = self.loc("question").input_value()
                events, elapsed, msg = self.click("book")
                assert msg["question"] == dict(kind="text", value=source)
                item = events[-1]["consultation"]
                assert (
                    events[0]["event"] == "letterhead"
                    and events[0]["text"] == item["title"]
                )
                self.tap("entryLog summary")
                bundle = self.fetch("getEntry")
                info, assets = unpack(bundle)
                assert (
                    info["status"] == item["status"]
                    and info["title"]["text"] == item["title"]
                )
                assert b64decode(item["question"]) == assets["question/image.png"]
                assert self.fetch("getTitle") == assets["title.eqg"]
                name = f"practice-{key}-{lang}"
                row = dict(
                    example=key,
                    lang=lang,
                    status=info["status"],
                    wall_s=elapsed,
                    digest=self.store(name + ".zip", bundle),
                    decisions=len(events) - 2,
                    marks=0,
                )
                if info["status"] == "opened":
                    assert (
                        self.fetch("getLeaf")
                        == assets["entry.png"]
                        == b64decode(item["page"])
                    )
                    page = ink.photo(assets["entry.png"])
                    actions = item["actions"]
                    assert actions == info["answer"]["actions"]
                    assert row["decisions"] == len(actions)
                    packet = Carrier.receive(lexicon(), assets["answer.eqg"])
                    if packet.ink.cells:
                        assert self.fetch("getMarks") == packet.payload
                    marks = [
                        x
                        for x in events
                        if x["event"] == "row" and x["ink"] is not None
                    ]
                    for j, (e, g, index, b) in enumerate(
                        zip(
                            marks,
                            packet.ink.cells,
                            (i for i in actions if i),
                            item["patches"],
                            strict=True,
                        )
                    ):
                        original = page.crop(item["boxes"][index - 1]).convert("RGBA")
                        assert e["index"] == j and original.size == g.original().size
                        assert original.tobytes() == g.rgba and g.digest == item[
                            "index"
                        ][index - 1].get(
                            "digest", info["entry"]["slots"][index - 1]["digest"]
                        )
                        assert (
                            b64decode(e["ink"])
                            == b64decode(b)
                            == assets[f"returned/{j+1}.png"]
                        )
                    assert len(packet.ink.cells) == self.loc("rows figure img").count()
                    row["marks"] = len(packet.ink.cells)
                    self.store(name + ".png", self.page.screenshot(full_page=True))
                    if not discussed:
                        self.tap("discuss")
                        ask = (
                            "这个词条提供了什么信息？请根据图页简要概括。"
                            if lang == "zh"
                            else "Briefly explain what the pictured entry says."
                        )
                        self.loc("question").fill(ask)
                        answer, _ = self.submit(
                            name + "-discussion", assets["entry.png"], ask
                        )
                        row["discussion"] = {
                            k: v for k, v in answer.items() if k != "text"
                        }
                        discussed = True
                else:
                    assert "entry.png" not in assets and len(events) == 2
                rows.append(row)
        return rows
