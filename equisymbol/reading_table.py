"""One visual reader for typed or photographed questions, returned glyphs and books.

Run python -m equisymbol.reading_table [--book PATH] [--shelf]. A PDF is
rendered locally. Search and writing use one open set of model weights.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import cv2
import torch

from radial.stream_folio import png
from . import ilm_memory as desk, study_reader as study
from .visual_dialogue import (
    page_phase,
    page_rhythm,
    reading,
    reading_edition,
    reference_action,
)


RHYTHM = "1c4db229f1f559426147a06817e5fee7b4d2a7a87233cdbdaca613dac0cb7657"
LAYOUT = (
    Path(__file__).resolve().parents[1] / "models/glyph-stream/page-rhythm/layout.json"
)


def show(reader, source):
    """Re-space only pure white and detect regions on the resulting page."""
    if source is None or source.page is None:
        raise ValueError("Open a page image before changing its spacing")
    original = source.picture()
    image, route = page_phase.project(original, "flow")
    page = reader.inspect(png(image))
    if page.page is None:
        raise ValueError("No positioned version of this image")
    # Inspect the model's *new* stream, including any crops or intersections.
    restored = route.recover(page.picture())
    if restored.tobytes() != original.tobytes():
        raise ArithmeticError("A marked point moved out of the page")
    return page, route


class Tab(desk.Tab):
    history_view = None

    def __init__(self, writers, search, autobook=False, detector=None):
        self.detector = detector
        self.old_question = None
        self.layouts = {}
        self.autobook = autobook
        super().__init__(writers)
        self.search = search

    def replace(self, field, item):
        result = super().replace(field, item)
        if field == "page":
            self.history_view = None
        elif field == "question":
            self.old_question = None
        self.layouts.pop(field, None)
        return result

    def close(self):
        self.old_question = None
        self.layouts.clear()
        self.history_view = None
        super().close()

    def _layout(self, msg):
        """Read one uploaded source in the proposed view. Retain its exact input."""
        from .sightline_room import material

        field = msg.get("field")
        if (
            set(msg) != {"op", "field", "tab", "version", "input"}
            or field not in ("question", "page")
            or msg["tab"] != self.token
            or not isinstance(msg["version"], int)
            or isinstance(msg["version"], bool)
            or msg["version"] != self.epoch
        ):
            raise ValueError("Attach an image to the current reading")
        tick = monotonic()
        item = material(self.reader, msg["input"])
        if item.page is None:
            return self.replace(field, item)
        image = item.picture()
        if image.width * image.height > page_rhythm.MAX:
            return self.replace(field, item)
        chosen, inverse, report = self.detector.read(image)
        next_item = item
        if inverse is not None:
            # Never trade a readable original for a layout outside camera limits.
            try:
                moved = self.reader.inspect(png(chosen))
                if moved.page is None:
                    raise ValueError("Layout needs a positioned stream")
                if inverse.recover(moved.picture()).tobytes() != image.tobytes():
                    raise ArithmeticError("Image did not survive layout inversion")
            except ValueError:
                inverse = None
                report.update(view="camera_limit", size=list(image.size))
            else:
                next_item = moved
        result = self.replace(field, next_item)
        if inverse is not None:
            if field == "page":
                self.history_view = item, inverse
            else:
                self.old_question = item, inverse
            result["view"]["spacing"] = dict(
                source=inverse.source, displayed=inverse.rendered, reversible=True
            )
        report["seconds"] = monotonic() - tick
        self.layouts[field] = report
        result["view"]["layout"] = report
        return result

    def restore_question(self, msg):
        if (
            set(msg) != {"tab", "version", "op"}
            or msg["tab"] != self.token
            or not isinstance(msg["version"], int)
            or isinstance(msg["version"], bool)
            or msg["version"] != self.epoch
            or self.old_question is None
        ):
            raise ValueError("There is no original attachment to restore")
        old, route = self.old_question
        received = self.slot["question"].picture()
        if route.recover(received).tobytes() != old.picture().tobytes():
            raise ValueError("The attached question has changed")
        return self.replace("question", old)

    def spacing(self, msg):
        if (
            set(msg) != {"op", "tab", "version", "flow"}
            or not isinstance(msg["flow"], bool)
            or not isinstance(msg["version"], int)
            or isinstance(msg["version"], bool)
            or msg["tab"] != self.token
            or msg["version"] != self.epoch
        ):
            raise ValueError("Start with the current page")
        previous = self.history_view
        item = self.slot["page"]
        if msg["flow"]:
            if previous is not None:
                raise ValueError("Spacing already applied")
            new, route = show(self.reader, item)
            result = self.replace("page", new)
            self.history_view = item, route
            result["view"]["spacing"] = dict(
                source=route.source, displayed=route.rendered, reversible=True
            )
        else:
            if previous is None or item is None:
                raise ValueError("No previous spacing")
            original, route = previous
            if route.recover(item.picture()).tobytes() != original.picture().tobytes():
                raise ValueError("Source changed")
            # Restore the *same* positioned stream including the original regions.
            result = self.replace("page", original)
        return result

    def _decision(self, msg):
        # Only a new, visual question to the original writer may use the tool.
        if not self.autobook or msg["op"] != "write":
            raise ValueError("Enable the optional automatic reference decision")
        if (
            msg.get("tab") != self.token
            or not isinstance(msg.get("version"), int)
            or isinstance(msg["version"], bool)
            or msg["version"] != self.epoch
        ):
            raise ValueError("This question has changed. Use the current one.")
        if (
            msg.get("mode", "ask") != "ask"
            or msg.get("arm", "original") != "original"
            or msg.get("sight") is not True
            or self.slot["page"] is not None
            or msg.get("follow", False) is not False
            or msg.get("shelf", False) is not False
            or {"input", "caption"} <= msg.keys()
        ):
            raise ValueError("Open a new visual question without a separate page")
        if (
            set(msg)
            - {
                "tab",
                "version",
                "op",
                "mode",
                "arm",
                "sight",
                "follow",
                "shelf",
                "input",
                "caption",
                "limit",
                "labels",
            }
            or not isinstance(msg.get("limit", 192), int)
            or isinstance(msg.get("limit"), bool)
            or not 1 <= msg.get("limit", 192) <= 512
        ):
            raise ValueError("Invalid visual question")
        start = monotonic()
        request = desk.ui.reading_desk.question(self, msg)
        with self.app._gate.turn():
            base = self.app._gate.base
            plane = reading_edition.question(base.proc, request)
            choice, packet = reference_action.decide(base.net, base.proc, plane)
        mark = reading.restore({"glyphs.eqg": packet}).spelling()
        if mark not in ("A", "B") or choice.book != (mark == "A"):
            raise ArithmeticError("Unreadable reference action")
        section = dict(
            method="two_orders",
            action="book" if mark == "A" else "ordinary",
            letter=mark,
            stream=desk.ui.encoded(packet),
            margin=choice.margin,
            book_first=choice.first,
            book_last=choice.second,
            positions=plane.length,
            seconds=monotonic() - start,
        )
        if mark == "A":
            msg = dict(msg, mode="illustrate", shelf=self.app.library is not None)
        return msg, section

    def act(self, msg, send):
        action = None
        if msg["op"] == "original_question":
            return self.restore_question(msg)
        if (
            self.detector is not None
            and msg["op"] == "put"
            and isinstance(msg.get("input"), dict)
            and msg["input"].get("kind") == "image"
        ):
            return self._layout(msg)
        if "autobook" in msg:
            msg = dict(msg)
            auto = msg.pop("autobook")
            if not isinstance(auto, bool):
                raise ValueError("Choose a switch position")
            if auto:
                msg, action = self._decision(msg)
        if msg["op"] == "spacing":
            return self.spacing(msg)
        if msg["op"] == "find" and self.search is not None:
            from .volume_room import find

            return find(self.search, self, msg)
        result = super().act(msg, send)
        if action is not None:
            answer = result["answer"]
            answer["trace"]["reference_action"] = action
            answer["seconds"] += action["seconds"]
            if answer.get("first") is not None:
                answer["first"] += action["seconds"]
        if result.get("answer"):
            attached = {
                k: v
                for k, v in self.layouts.items()
                if k == "page" or "input" not in msg
            }
            if attached:
                result["answer"]["trace"]["layout_decision"] = attached
        if self.history_view is not None and result.get("answer"):
            _, route = self.history_view
            result["answer"]["trace"]["page_spacing"] = dict(
                view=self.layouts.get("page", {}).get("view", "flow"),
                original=[route.width, route.height],
                displayed=route.size,
                original_rgb=route.source,
                displayed_rgb=route.rendered,
            )
        return result


def script(book):
    src = study.scripts().decode()
    changes = [
        (
            "    ui.question = d.view || null;",
            "    ui.question = d.view || null;\n    questionSpacing(ui.question);",
        ),
        ("  ui.source = v;", "  ui.source = v;\n  showSpacing(v);"),
    ]
    changes.extend(
        [
            (
                '  $("sightbox").hidden = !ask || ui.arm === "observe";',
                '  $("sightbox").hidden = !ask || ui.arm === "observe";\n  bookPreference(ask,page);',
            ),
            ("  ui.model = d.model;", "  ui.model = d.model;\n  bookInit();"),
            (
                "    mode: ui.mode,",
                "    mode: ui.mode,\n    autobook: openAutomatically(),",
            ),
            (
                "  out.replaceChildren(top);",
                "  out.replaceChildren(top);\n  showChoice(out,data,entry.urls);",
            ),
        ]
    )
    if book:
        changes.extend(
            [
                (
                    "  out.replaceChildren(top);",
                    "  out.replaceChildren(top);\n  attachSearch(out,data);",
                ),
                (
                    "  ui.model = d.model;",
                    "  ui.model = d.model;\n  bookSize(ui.model.document);",
                ),
            ]
        )
    anchor = 'ui.zh = navigator.language.toLowerCase().startsWith("zh");'
    ui = desk.ui.UI
    code = (ui / "spacing.js").read_text()
    if book:
        code += "\n" + (ui / "volume.js").read_text()
    changes.append((anchor, code + "\n" + anchor))
    for old, new in changes:
        if src.count(old) != 1:
            raise RuntimeError(f"Incompatible visual controls at {old!r}")
        src = src.replace(old, new)
    return src.encode()


class Handler(study.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        name = self.path.partition("?")[0]
        if name == "/reader.js":
            data, mime = self.server.script, "text/javascript"
        elif name == "/reader.css":
            data, mime = self.server.style, "text/css"
        else:
            return super().do_GET()
        self.begin(200, mime, len(data))
        self.wfile.write(data)


class Room(desk.Room):
    def __init__(
        self, writers, search=None, port=8198, *, autobook=False, detector=None
    ):
        self.detector = detector
        self.autobook = autobook
        if search is not None and writers.app is not search.app:
            raise ValueError("Open the book with the same reader")
        self.script = script(search is not None)
        self.style = b"\n".join(
            (desk.ui.UI / file).read_bytes()
            for file in (
                "reader.css",
                "tray.css",
                "entry.css",
                "spacing.css",
                "volume.css",
            )
            if search is not None or file != "volume.css"
        )
        self.search = search
        super().__init__(writers, port)
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        if msg["op"] != "hello":
            return super().dispatch(key, msg, send)
        with self.lock:
            for old, (stamp, _) in list(self.tabs.items()):
                if old == key or monotonic() - stamp > 1200:
                    self.tabs.pop(old)[1].close()
            while len(self.tabs) >= 2:
                self.tabs.popitem(last=False)[1][1].close()
            tab = Tab(self.extras, self.search, self.autobook, self.detector)
            self.tabs[key] = (monotonic(), tab)
            model = dict(self.extras.about, autobook=self.autobook)
            if self.search is not None:
                c = dict(model["components"], page_search=self.search.net.W.numel())
                model = dict(
                    model,
                    document=dict(
                        pages=len(self.search.pages),
                        bytes=sum(p.codes.nbytes for p in self.search.pages),
                    ),
                    components=c,
                    parameters=sum(c.values()),
                )
            if self.detector is not None:
                parts = dict(
                    model["components"], layout_ridge=len(self.detector.weight) + 1
                )
                model = dict(
                    model, components=parts, parameters=sum(parts.values()), layout=True
                )
            return tab.state() | dict(model=model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--book", type=Path, help="PDF or directory of images or EQG packets"
    )
    parser.add_argument(
        "--index", type=Path, help="Retain or check a private page index"
    )
    parser.add_argument(
        "--shelf", action="store_true", help="Add the private reference collection"
    )
    parser.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--compiled", action="store_true")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Try a visual tool decision on new Original questions",
    )
    parser.add_argument(
        "--columns", default="auto", choices=("off", "auto", "required")
    )
    parser.add_argument("--port", type=int, default=8198)
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--layout",
        action="store_true",
        help="Try learned reversible spacing on attached pictures of horizontal print",
    )
    a = parser.parse_args(argv)
    detector = page_rhythm.Model.load(LAYOUT, RHYTHM) if a.layout else None
    if a.index and not a.book:
        parser.error("Choose --book when using --index")
    if not 0 <= a.port <= 65535:
        parser.error("Use a valid port")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    desk.read_card(desk.CARD, desk.RELEASE)
    with ExitStack() as stack:
        search = None
        if a.book:
            from .open_volume import volume, VolumeReader

            pages = stack.enter_context(volume(a.book))
        app = stack.enter_context(
            study.opened(a.device, a.folder, shelf=a.shelf, columns=a.columns)
        )
        if a.book:
            search = VolumeReader(app, pages, index=a.index)
        writers = desk.Writers(app)
        if a.compiled:
            from .compiled_ink import Compiled

            writers = Compiled(writers)
        with Room(writers, search, a.port, autobook=a.auto, detector=detector) as room:
            print(f"http://127.0.0.1:{room.server_port}/", flush=True)
            try:
                room.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
