"""The visual reading table with a lossless stream of marks for every photograph.

A source with no proposed words is allowed. Rebuild the model's input from
authenticated glyph packets before accepting a new page or question.
"""

from __future__ import annotations
import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
import os

import cv2
import torch

from . import glyph_page, reading_table as table
from .visual_dialogue import fragment_page as f, ink, layout, reading, workspace

KIND = "eqg-page"


def transmit(item):
    """Cross a byte boundary even when sender and receiver share a process."""
    if item is None or item.page is None:
        return item, None, None
    stream = f.Stream.extract(item.page)
    packets = stream.pack()
    received = f.Stream.unpack(packets)
    fresh = reading.take(received.layers())
    if item != fresh:
        raise ArithmeticError("Reassembled page and original marks differ")
    meta = dict(
        proposals=received.count,
        fragments=len(received.fragments),
        packets=len(packets) - 1,
        view="complete",
        bytes=sum(map(len, packets.values())),
        rgb=ink.visual_hash(fresh.picture()),
    )
    return fresh, packets, meta


def upload(value):
    if (
        not isinstance(value, dict)
        or set(value) != {"kind", "value"}
        or value["kind"] != KIND
    ):
        raise ValueError("Choose a saved mark page")
    data = value["value"]
    if not isinstance(data, dict) or not 1 <= len(data) <= 1 + f.MAX_BLOCKS:
        raise ValueError("Invalid page file")
    files = {k: workspace.decoded(v) for k, v in data.items()}
    return reading.take(f.Stream.unpack(files).layers())


def download(item):
    records = f.Stream.extract(item.page).pack()
    if sum(map(len, records.values())) > 33 << 20:
        raise ValueError("Save a smaller page, or use the local glyph_page command")
    return dict(kind=KIND, value={k: workspace.encoded(v) for k, v in records.items()})


def project(packets, mode):
    src = f.Stream.unpack(packets)
    if mode == "complete":
        return reading.take(src.layers())
    if mode not in f.VIEWS:
        raise ValueError("Unknown mark layer")
    pic = src.render(mode)
    carried = src.places if mode == "words" else ()
    return reading.take(layout.Page.take(pic, carried))


class FromInk:
    """An image comes through the very same detector as the file interface.

    Downstream language methods are shared. This only replaces image ingress,
    so a failed detection also travels as small marks rather than a full photo.
    """

    def __init__(self, model, camera):
        self.model = model
        self.camera = camera

    def __getattr__(self, name):
        return getattr(self.model, name)

    def inspect(self, item):
        if isinstance(item, bytes):
            return reading.take(layout.read(self.camera, ink.photo(item)))
        return self.model.inspect(item)


class Tab(table.Tab):
    master = None
    summary = None
    flow_source = None
    orientation = "complete"

    def close(self):
        self.master = self.summary = self.flow_source = None
        super().close()

    def replace(self, field, item):
        rebuilt, packets, meta = transmit(item)
        out = super().replace(field, rebuilt)
        if field == "page":
            self.master, self.summary, self.orientation = packets, meta, "complete"
            self.flow_source = None
        if meta is not None:
            out["view"]["marks"] = dict(meta)
        return out

    def store(self, field):
        if (
            field in self.slot
            and self.slot[field] is not None
            and self.slot[field].page is not None
        ):
            return download(self.slot[field])
        return super().store(field)

    def act(self, msg, send):
        data = msg.get("input")
        restore = (
            msg["op"] == "put" and isinstance(data, dict) and data.get("kind") == KIND
        )
        if restore or msg["op"] == "layer":
            if (
                self.token != msg.get("tab")
                or not workspace.integer(msg.get("version"))
                or self.epoch != msg["version"]
            ):
                raise ValueError("Reopen the page to continue")
            if restore:
                if (
                    set(msg) != {"op", "tab", "version", "field", "input"}
                    or msg["field"] not in self.slot
                ):
                    raise ValueError("Select the question or page input")
                return self.replace(msg["field"], upload(data))
            if set(msg) != {"op", "tab", "version", "view"} or self.master is None:
                raise ValueError("Open a mark page first")
            mode = msg["view"]
            # Rebuild from the complete master on every switch. The model and
            # future downloads see *only* the selected view. Undo is lossless.
            image = project(self.master, mode)
            if self.orientation == "complete":
                self.flow_source = (self.history_view, self.layouts.get("page"))
            out = super().replace("page", image)
            if mode == "complete" and self.flow_source is not None:
                previous, route = self.flow_source
                self.history_view = previous
                if route is not None:
                    self.layouts["page"] = route
                if previous is not None:
                    _, transform = previous
                    out["view"]["spacing"] = dict(
                        source=transform.source,
                        displayed=transform.rendered,
                        reversible=True,
                    )
            self.orientation = mode
            out["view"]["marks"] = dict(self.summary, view=mode)
            return out
        if msg["op"] == "spacing" and self.orientation != "complete":
            raise ValueError("Restore the complete page before changing spacing")
        out = super().act(msg, send)
        if out.get("answer") and self.master is not None:
            out["answer"]["trace"]["mark_stream"] = dict(
                self.summary,
                view=self.orientation,
                active_rgb=ink.visual_hash(self.slot["page"].picture()),
            )
        return out


def script(original):
    src = original.decode()
    js = (Path(__file__).with_name("ilm_ui") / "layers.js").read_text()
    steps = (
        ('ui.zh = navigator.language.toLowerCase().startsWith("zh");', js + "\n"),
        ('  $("regions").checked = false;', "  layersOfPage(v);\n"),
        (
            '    if (value && value.kind === "positioned")',
            '    if (value && value.kind === "eqg-page") return value;\n',
        ),
    )
    for key, text in steps:
        if src.count(key) != 1:
            raise RuntimeError(f"Unexpected reading table at {key!r}")
        src = src.replace(key, text + key)
    return src.encode()


class Room(table.Room):
    def __init__(self, writers, *args, alphabet=False, **kwargs):
        super().__init__(writers, *args, **kwargs)
        self.word_detector = glyph_page.public_detector()
        self.alphabet = alphabet
        if alphabet:
            from . import writing_table

            self.script = writing_table.controls(self.script)
        self.script = script(self.script)
        self.style += (
            b"\n" + (Path(__file__).with_name("ilm_ui") / "layers.css").read_bytes()
        )

    def dispatch(self, key, msg, send):
        if msg["op"] != "hello":
            if self.alphabet:
                return self.extras.app.on_request(super().dispatch, key, msg, send)
            return super().dispatch(key, msg, send)
        with self.lock:
            for old, (stamp, _) in list(self.tabs.items()):
                if old == key or monotonic() - stamp > 1200:
                    self.tabs.pop(old)[1].close()
            while len(self.tabs) >= 2:
                self.tabs.popitem(last=False)[1][1].close()
            tab = Tab(self.extras, self.search, self.autobook, self.detector)
            tab.reader = FromInk(tab.reader, self.word_detector)
            self.tabs[key] = (monotonic(), tab)
            model = dict(self.extras.about, autobook=self.autobook, mark_stream=True)
            parts = dict(
                model["components"],
                fragment_detector=sum(
                    p.numel() for p in self.word_detector.parameters()
                ),
            )
            if self.search is not None:
                parts["page_search"] = self.search.net.W.numel()
                model["document"] = dict(
                    pages=len(self.search.pages),
                    bytes=sum(p.codes.nbytes for p in self.search.pages),
                )
            if self.detector is not None:
                parts["layout_ridge"] = len(self.detector.weight) + 1
                model["layout"] = True
            model.update(components=parts, parameters=sum(parts.values()))
            return tab.state() | dict(model=model)


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--alphabet", choices=("index", "page"))
    p.add_argument("--folder", type=Path)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--shelf", action="store_true")
    p.add_argument("--port", type=int, default=8198)
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--columns", default="auto", choices=("off", "auto", "required"))
    p.add_argument("--compiled", action="store_true")
    p.add_argument("--layout", action="store_true")
    p.add_argument("--auto", action="store_true")
    p.add_argument("--book", type=Path)
    p.add_argument("--index", type=Path)
    a = p.parse_args(args)
    if not 0 <= a.port <= 65535 or (a.index and not a.book):
        p.error("Choose a valid port and supply a book for the page index")
    if a.alphabet:
        from . import writing_table

        writing_table.marks.accepted(a.alphabet)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    table.desk.read_card(table.desk.CARD, table.desk.RELEASE)
    detector = (
        table.page_rhythm.Model.load(table.LAYOUT, table.RHYTHM) if a.layout else None
    )
    with ExitStack() as stack:
        app = stack.enter_context(
            table.study.opened(a.device, a.folder, shelf=a.shelf, columns=a.columns)
        )
        if a.alphabet:
            app = writing_table.Reader(app, a.alphabet)
        search = None
        if a.book:
            from .open_volume import volume, VolumeReader

            pages = stack.enter_context(volume(a.book))
            search = VolumeReader(app, pages, index=a.index)
        writers = table.desk.Writers(app)
        if a.compiled:
            from .compiled_ink import Compiled

            writers = Compiled(writers)
        with Room(
            writers,
            search,
            a.port,
            autobook=a.auto,
            detector=detector,
            alphabet=bool(a.alphabet),
        ) as room:
            print(f"http://127.0.0.1:{room.server_port}/", flush=True)
            try:
                room.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
