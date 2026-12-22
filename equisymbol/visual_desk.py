"""Return the first and second visual decisions in one private reading desk."""

from __future__ import annotations
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import monotonic
import argparse

import torch
from . import reading_desk as desk, reading_lab as lab, coupled, find_print
from .visual_dialogue import ink, print_location
from .visual_dialogue.workspace import encoded
from radial.stream_folio import png


def support(page, choice):
    mark = choice.packet.ink.cells[0]
    actual = page.crop(choice.bounds).convert("RGBA")
    if mark.rgba != actual.tobytes() or mark.original().size != actual.size:
        raise ValueError("Region does not match the open source.")
    return dict(
        box=choice.bounds,
        stream=encoded(choice.packet.payload),
        digest=sha256(choice.packet.payload).hexdigest(),
        png=encoded(png(actual)),
    )


class Reader(coupled.Reader):
    def __init__(self, base, device):
        super().__init__(base)
        self.finder = find_print.Finder.load(device)

    @property
    def about(self):
        info = super().about
        parts = dict(info["components"])
        parts.update({"search_" + k: v for k, v in self.finder.components.items()})
        return dict(
            info,
            components=parts,
            parameters=sum(parts.values()),
            optical_weights=self.finder.pins,
        )

    @torch.inference_mode()
    def read_print(self, query, page):
        """Keep the existing area and boundary heads on exactly one observation."""
        with self._gate.turn(ink=True):
            results, obs, hw = self._area.inspect(
                query, page=page, typed=False, phrase=True, limit=32
            )
            previous = copy(self._word)
            logged = []

            def record(*args):
                value = self._word.net(*args)
                logged.append(value.detach().reshape(-1, 5).cpu().numpy())
                return value

            previous.net = record
            inspection = coupled._both(
                self._ink, results[self._area.rules[0]], previous, obs, hw
            )
            (raw,) = logged
            field = print_location.edges(raw, hw)
            image = inspection.word.reply.turn.page.picture()
            if print_location.locate(raw, hw, image.size).box != inspection.word.bounds:
                raise ArithmeticError("Initial map changed.")
            evidence = lab.inspect(inspection)
            visible = inspection.word.answer.displayed.ink
            current = self.finder.locate(
                (image, self.finder.net.inspect(image)), visible, field
            )
            return dict(
                evidence, returned=support(image, current), optics=current.detail
            )

    @torch.inference_mode()
    def locate(self, question, page):
        with self._gate.turn():
            image = page.picture()
            strip = question.glyphs if question.page is None else question.picture()
            result = self.finder.search(
                strip, view=(image, self.finder.net.inspect(image))
            )
            if result.query is None:
                raise ValueError("Supply a visible word or mark.")
            preview = image.copy()
            preview.thumbnail((1440, 1440))
            return dict(
                preview=encoded(png(preview)),
                returned=support(image, result),
                optics=result.detail,
                source=ink.visual_hash(image),
                size=list(image.size),
            )


@contextmanager
def opened(device="0", folder=None):
    with desk.opened(device, folder) as base:
        yield Reader(base, "cpu" if device == "cpu" else "cuda:" + device)


class Tab(lab.Tab):
    def act(self, msg, send):
        op = msg["op"]
        if op not in ("evidence", "find"):
            return super().act(msg, send)
        if msg.get("tab") != self.token or msg.get("version") != self.epoch:
            raise ValueError("The source changed. Try again.")
        if set(msg) - {"op", "tab", "version", "caption", "input"}:
            raise ValueError("Expected a photo and one request.")
        if "input" in msg and "caption" in msg:
            raise ValueError("Choose a single visual request.")
        page = self.slot["page"]
        if page is None:
            raise ValueError("Open the source first.")
        start = monotonic()
        question = desk.question(self, msg)
        fn = self.app.read_print if op == "evidence" else self.app.locate
        data = fn(question, page)
        return self.state() | {op: dict(data, seconds=monotonic() - start)}


def shell():
    template = lab.shell()
    tag = b'<script defer src="/coupled.js"></script>'
    if template.count(tag) != 1:
        raise ValueError("Check desk version")
    return template.replace(
        tag,
        b'<link rel="stylesheet" href="/look.css"><script defer src="/look.js"></script>',
    )


class Handler(lab.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        key = self.path.partition("?")[0]
        if key == "/":
            body, mime = shell(), "text/html"
        elif key in ("/look.js", "/look.css"):
            body = (lab.UI / key[1:]).read_bytes()
            mime = "text/javascript" if key.endswith(".js") else "text/css"
        else:
            return super().do_GET()
        self.begin(200, mime, len(body))
        self.wfile.write(body)


class Room(lab.Room):
    def __init__(self, app, port=8198):
        super().__init__(app, port)
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        if msg["op"] != "hello":
            return super().dispatch(key, msg, send)
        with self.lock:
            for old, (stamp, t) in list(self.tabs.items()):
                if old == key or monotonic() - stamp > 1200:
                    self.tabs.pop(old)
                    t.close()
            while len(self.tabs) >= 2:
                self.tabs.popitem(last=False)[1][1].close()
            item = Tab(self.app)
            self.tabs[key] = (monotonic(), item)
            return item.state() | dict(model=self.app.about)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8198)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--folder", type=Path)
    a = p.parse_args(argv)
    if not 0 <= a.port <= 65535:
        p.error("Specify a valid local port")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with opened(a.device, a.folder) as model, Room(model, a.port) as room:
        print(f"http://127.0.0.1:{room.server_port}/", flush=True)
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
