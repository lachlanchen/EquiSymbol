"""Drive the installed public page over loopback. No scoring keys or case metadata."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
from threading import Thread
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from equisymbol import reading_desk as desk
from equisymbol.visual_dialogue import ink, reading
from equisymbol.visual_dialogue.workspace import decoded
from radial.stream_folio import png

# A test helper copied to the checkout by the parent. Neither file enters the product.
if __package__:
    from research.answer_region.visit import Browser as Base, digest, verify_strip
else:
    from inspection_visit import Browser as Base, digest, verify_strip

A = Path("evidence/stream-v1/reading-desk")


class Observed(desk.Room):
    def dispatch(self, key, msg, send):
        result = super().dispatch(key, msg, send)
        op = msg["op"]
        self.called = op
        if op == "ask":
            self.ordinary = result["answer"], self.tabs[key][1].reply.answer
            self.follow = result["follow"]
            self.route = {
                k: msg[k] for k in ("sight", "follow", "view", "document", "limit")
            }
        elif op in ("locate", "compare"):
            self.last = op, result["record"], result["seconds"]
        elif op in ("quote", "drawings"):
            self.output = result["quote" if op == "quote" else "illustration"]
        return result


class Session(Base):
    def question(self):
        return next(reversed(self.server.tabs.values()))[1].slot["question"]

    def save(self, filename, raw):
        path = self.folder / filename
        if (
            not path.is_relative_to(self.folder)
            or ".." in path.parts
            or path.suffix not in (".eqg", ".png")
            or path.exists()
        ):
            raise ValueError("Check example filename")
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(raw)
        return digest(raw)

    def click(self, selector, op):
        self.server.called = None
        self.p.locator(selector).click()
        self.ready()
        assert self.server.called == op, (selector, op, self.server.called)

    def clear(self):
        self.click("#clear", "hello")
        assert self.source() is self.question() is None

    def choose(self, path, as_question=False):
        p = self.p
        with p.expect_file_chooser() as item:
            p.locator("#upload" if as_question else "#choose").click()
        item.value.set_files(path)
        p.locator(
            "#fileBox:not([hidden])" if as_question else "#seen:not([hidden])"
        ).wait_for()
        self.ready()
        supplied = self.question() if as_question else self.source()
        with Image.open(path) as original:
            assert ink.visual_hash(supplied.picture()) == ink.visual_hash(
                original.convert("RGB")
            )

    def sample(self, name, statement):
        p = self.p
        p.locator("#sample-" + name).click()
        p.wait_for_function(
            "q => document.querySelector('#query').value===q", arg=statement
        )
        self.ready()

    def document(self, is_doc):
        p = self.p
        p.locator(".settings summary").click()
        p.locator("#document").set_checked(is_doc)
        p.locator("#view").select_option("full2560")
        p.locator(".settings summary").click()

    def ask(self, name, q, follow=False, visual=True):
        p = self.p
        p.locator("#query").fill(q)
        if p.locator("#follow").is_visible():
            p.locator("#follow").set_checked(follow)
        if p.locator("#visual").is_enabled():
            p.locator("#visual").set_checked(visual)
        source = self.source()
        self.click("#send", "ask")
        v, a = self.server.ordinary
        route = self.server.route
        assert route["follow"] is follow
        assert self.source() is source and v["text"] == a.text and v["stop"] == a.stop
        assert v["raw"] == a.raw.fingerprint
        assert p.locator(".answer > img").last.get_attribute("src").endswith(v["png"])
        packet = decoded(v["stream"])
        assert packet == a.displayed.payload
        values = verify_strip(v)
        if self.server.follow and source is not None:
            assert p.locator(".turn").last.locator(".independent").is_visible()
        self.download(
            p.locator(".turn").last.locator(".actions button:visible").first,
            name + ".eqg",
            packet,
        )
        assert self.save(name + "-reply.png", decoded(v["png"])) == values["png"]
        saved = self.save(name + "-question.png", png(self.question().picture()))
        if source is not None:
            self.save(name + "-page.png", png(source.picture()))
        print("read", name, v["path"], v["stop"], v["count"], flush=True)
        return {k: r for k, r in v.items() if k not in ("png", "stream")} | dict(
            receipt=values,
            route=route,
            next_turn=self.server.follow,
            text_in=q,
            question_png=saved,
            decisions=list(a.feedback),
        )

    def reenter(self, turn, data, name):
        raw = decoded(data["answer.eqg"])
        strip = reading.opaque(raw)
        self.download(turn.locator(".save-letters"), name + "-browser.eqg", raw)
        turn.locator(".place-letters").click()
        self.ready()
        assert (
            self.server.called in ("put", "inspect") and self.source().glyphs == strip
        )
        assert self.source() == desk.plate(data["answer.eqg"])
        return dict(
            glyphs=len(strip),
            fingerprint=strip.fingerprint,
            plate=self.save(name + "-placed.png", png(self.source().picture())),
        )

    def drawings(self, ask, name):
        p = self.p
        if name == "water":
            self.sample("forms", ask[name])
        else:
            self.choose(A / "sun.png", as_question=True)
        self.click("#drawings", "drawings")
        data = self.server.output
        rec, pics = data["record"], data["pictures"]
        turn = p.locator(".turn.drawings").last
        for f, v in pics.items():
            assert self.save(name + "/" + f, decoded(v)) == rec["files"][f]
        rows = rec["rows"]
        assert turn.locator(".book-pictures li").count() == len(rows)
        self.screen(name + "-forms")
        record = dict(
            question=ask[name], record=rec, issued=list(pics), seconds=data["seconds"]
        )
        if rows:
            strip = reading.opaque(decoded(pics["answer.eqg"]))
            assert len(strip) == len(rows)
            for j, row in enumerate(rows):
                assert png(strip.cells[j].original()) == decoded(pics[row["original"]])
                assert (
                    turn.locator(".book-pictures li img")
                    .nth(j)
                    .get_attribute("src")
                    .endswith(pics[row["original"]])
                )
            record["received"] = self.reenter(turn, pics, name)
            if len(rows) > 1:
                record["observe"] = self.ask(name + "-compare", ask["observe"])
                self.screen(name + "-observation")
        return record

    def tables(self, qs):
        self.sample("document", qs[0])
        out = {"first": self.ask("table-first", qs[0])}
        assert out["first"]["route"]["document"]
        self.document(False)
        if out["first"]["next_turn"]:
            out["follow"] = self.ask("table-follow", qs[1], follow=True)
        self.document(True)
        out["fresh"] = self.ask("table-fresh", qs[2])
        self.screen("tables")
        return out

    def inputs(self, q):
        p = self.p
        self.clear()
        self.sample("document", q)
        p.locator("#query").fill("")
        model = self.server.engine.reader
        item = model.compose(q)
        ids = model.proc.tokenizer.encode(q, add_special_tokens=False)
        packet = {"vocabulary": "qwen", "ids": ids}
        (self.folder / "question.json").write_text(json.dumps(packet))
        glyphs = reading.Carrier.make(reading.lexicon(), item.glyphs)
        self.save("question.eqg", glyphs.payload)
        out = {}
        for mode, ext in [("tokens", "json"), ("glyphs", "eqg")]:
            with p.expect_file_chooser() as event:
                p.locator("#upload").click()
            event.value.set_files(self.folder / ("question." + ext))
            p.locator("#fileBox:not([hidden])").wait_for()
            self.ready()
            assert self.question().glyphs == item.glyphs
            out[mode] = self.ask("table-" + mode, "")
        self.screen("inputs")
        return out

    def coffee(self, qs):
        self.clear()
        p = self.p
        self.sample("cup", qs[0])
        self.document(False)
        response = []
        for k, q in zip(("en", "zh"), qs, strict=True):
            name = "coffee-" + k
            r = self.ask(name, q)
            p.locator("#query").fill(q)
            area = self.area(name + "-evidence")
            tools = self.server.last[1]
            self.save(name + "-evidence-reply.png", decoded(tools["answer"]["png"]))
            verdict = self.comparison(name + "-voices")
            for call in self.server.last[1]["rows"]:
                self.save(
                    name + "-" + call["id"] + ".png", decoded(call["answer"]["png"])
                )
            p.locator("#query").fill("")
            response.append(dict(read=r, area=area, verdict=verdict))
        return response

    def ledger(self, name, queries):
        self.clear()
        p = self.p
        self.choose(A / (name + ".png"))
        rows = []
        turn = p.locator(".turn.quote")
        for i, q in enumerate(queries):
            for flag in (False, True):
                suffix = "print" if flag else "typed"
                case = name + "-" + str(i) + "-" + suffix
                p.locator("#visual").set_checked(flag)
                p.locator("#query").fill(q)
                self.click("#quote", "quote")
                response = self.server.output
                entry = response["record"]
                files = response["images"]
                output = entry["output"]
                assert entry["question"] == ("picture" if flag else "typed")
                assert entry["files"]["page.png"] == digest(
                    png(self.source().picture())
                )
                for f, txt in files.items():
                    assert self.save(case + "/" + f, decoded(txt)) == entry["files"][f]
                for j, tex in enumerate(response["previews"]):
                    self.save(case + "/assignment-" + str(j) + ".png", decoded(tex))
                if output["stop"] == "complete":
                    assert (
                        turn.last.locator(".picked").get_attribute("data-sha")
                        == output["eqg"]
                    )
                    assert (
                        turn.last.locator(".mark-image")
                        .get_attribute("src")
                        .endswith(files["answer.png"])
                    )
                rows.append(
                    dict(
                        key=case,
                        question=q,
                        visual=flag,
                        record=entry,
                        seconds=response["seconds"],
                    )
                )
        self.screen(name)
        # Round trip the first available mark. Later turns use the same page.
        if p.locator(".turn.quote .place-letters").count():
            winner = next(
                r for r in rows if r["record"]["output"]["stop"] == "complete"
            )
            j = rows.index(winner)
            from equisymbol.visual_dialogue.workspace import encoded

            command = encoded((self.folder / winner["key"] / "answer.eqg").read_bytes())
            winner["received"] = self.reenter(
                turn.nth(j), {"answer.eqg": command}, name
            )
        return rows

    def run(self, ask, ledgers):
        self.start()
        p = self.p
        self.screen("desk")
        table = self.tables(ask["table"])
        extra = self.inputs(ask["table"][0])
        coffee = self.coffee(ask["coffee"])
        history = {}
        for name in ("water", "sun"):
            self.clear()
            history[name] = self.drawings(ask, name)
        parcel = {r["name"]: self.ledger(r["name"], r["queries"]) for r in ledgers}
        self.clear()
        assert self.source() is None and self.question() is None and not self.errors
        p.close()
        return dict(
            table=table, extra=extra, coffee=coffee, history=history, parcel=parcel
        )


def serve(tools, folder, args):
    with Observed(tools, 0) as server:
        addr = server.server_address
        t = Thread(target=server.serve_forever)
        t.start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    records = Session(server, browser, folder).run(**args)
                finally:
                    browser.close()
        finally:
            server.shutdown()
            t.join()
    with socket.socket() as probe:
        assert probe.connect_ex(addr) != 0
    assert not any(d.in_use for d in tools.photo.panel.deltas.values() if d is not None)
    meta = tools.about()
    return records | dict(
        port_closed=True,
        components=meta["components"],
        parameters=meta["parameters"],
        model=tools.photo.panel.model,
    )


def main(root):
    folder = Path(root)
    args = json.loads((folder / "prompts.json").read_text())
    tick = perf_counter()
    with desk.opened("0") as tools:
        torch.cuda.synchronize()
        start = perf_counter()
        result = serve(tools, folder, args)
        torch.cuda.synchronize()
        result.update(
            load_s=start - tick,
            wall_s=perf_counter() - tick,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    (folder / "output.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
