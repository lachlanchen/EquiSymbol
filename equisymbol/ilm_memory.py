"""Optional reading forecast and visual value memories on the same local ILM reading desk.

Run python -m equisymbol.ilm_memory --serve, or give a question and
a fresh folder. The default writer remains the original.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import cv2
import torch

from . import ilm_reader as base, ilm_room as ui, reading_recipes as recipes
from .visual_dialogue import reading_notebook, visual_values as v
from .visual_dialogue import sightline_session as speech, writing_span as span
from .visual_dialogue import reading_gain as gain, reading_rotation as rotation
from .visual_dialogue import exchange, reading_edition, workspace, reading
from . import visible_prefix as visible, glyph_tray
from .visual_dialogue import ink_spacing
from radial.stream_folio import png
from base64 import b64decode

# The release file is supplied with the independently checked weights.
ROOT = Path(__file__).resolve().parents[1] / v.ROOT
CARD = ROOT / "release.json"
RELEASE = "34a39022feec7dd3fa998cc8fc89f09931f0b9b6059ce02d7315d8256de6d050"
EXTRA = ("line", *v.ARMS)
EXTENSIONS = (*EXTRA, "observe")
ARMS = (*recipes.WRITERS, *EXTENSIONS)


def read_card(path, pin):
    if not pin:
        raise ValueError("Install the checked visual memory release first")
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError("The installed visual memory record has changed")
    card = json.loads(data)
    if set(card["models"]) != set(v.ARMS) or card["parameters"] != v.COUNT:
        raise ValueError("Incomplete visual memory release")
    return card


def metadata(base_info, arm, digest):
    counts = dict(base_info["components"])
    if arm == "line":
        counts.update(forecast=span.PARAMETERS, plane=rotation.COUNT)
    else:
        counts["visual_values"] = v.COUNT
    return dict(
        base_info,
        components=counts,
        parameters=sum(counts.values()),
        arm=arm,
        adapter_sha256=digest,
        operation="Choose a reader from the question and page"
        if arm == "line"
        else "Read with learned visual values",
    )


def citations(packet, aligned):
    """Keep only referenced cells, preserving identity, multiplicity and order."""
    book = reading.opaque(packet)
    keep = []
    previous = -1
    for row in aligned:
        i = row["cell"]
        if not (
            isinstance(i, int)
            and not isinstance(i, bool)
            and previous < i < len(book)
            and book.cells[i].digest == row["digest"]
        ):
            raise ValueError("Wrong drawing address")
        keep.append(book.cells[i])
        previous = i
    return pack(visible.Folio(tuple(keep)))


def pack(folio):
    if not 1 <= len(folio) <= visible.MAX_CELLS:
        raise ValueError("Choose a stream containing 1 to 64 marks")
    return visible.Carrier.make(visible.lexicon(), folio).payload


def observe(app, page, question, limit, report=None):
    if page is None:
        raise ValueError("Start from drawings in an answer or add an EQG source")
    source = app._gate.base.inspect(page)
    data = pack(source.glyphs)
    item = visible.follow(
        app,
        data,
        question,
        limit=limit,
        before_feedback=None if report is None else lambda _, i, mark: report(i, mark),
    )
    meta, files = item.export()
    meta.update(
        version="observe/1",
        system=app.about,
        writer="observe",
        operation="quote and describe",
        text=item.words.text,
        stop=item.words.stop,
        descriptors=source.inspect(),
    )
    return meta, files, item


def paragraph(raw):
    """Bound a second, reader-facing proof. The original is always available."""
    run = reading.opaque(raw)
    if (
        not len(run)
        or len(run) > 2048
        or any(c.width > 928 for c in run.cells)
        or sum(c.width * c.height for c in run.cells) > 2_097_152
    ):
        return None
    try:
        sheet, cuts = ink_spacing.display(run, paragraph=True)
    except ValueError:
        # A very tall column can exceed the page limit at paragraph width.
        return None
    if sheet.width * sheet.height > 3_145_728:
        return None
    if ink_spacing.recover(sheet, cuts["cells"]) != run:
        raise ArithmeticError("Display would lose a returned mark")
    return png(sheet), (json.dumps(cuts, separators=(",", ":")) + "\n").encode()


def scripts():
    # Carry forward the tested viewer unchanged apart from these named actions.
    body = (ui.UI / "reader.js").read_text()

    def insert(anchor, extra):
        nonlocal body
        if body.count(anchor) != 1:
            raise RuntimeError("Unexpected reading desk script")
        body = body.replace(anchor, extra)

    a = 'if (data.size) picture(main, data.png, "Answer");'
    insert(a, 'if (data.size) picture(main, data.paragraph || data.png, "Answer");')
    a = 'saved(actions, entry.urls, "answer.png", "PNG ↓", data.png, "image/png");'
    insert(
        a,
        """if (data.paragraph) {
      saved(actions,entry.urls,"sheet.png",lang("Page ↓","排版 ↓"),data.paragraph,"image/png");
      saved(actions,entry.urls,"cuts.json",lang("Cuts ↓","裁切 ↓"),data.cuts,"application/json");
      const see=node("button","read-picture",lang("Read as image","按图片重读"));
      see.type="button";
      see.onclick=()=>run(async()=>{
        if (ui.question) await put(null,"question");
        await put(await payload(new File([bytes(data.paragraph)],"sheet.png",{type:"image/png"})));
        ui.arm="original";
        $("sight").checked=true;
        $("query").value="";
        mode("ask");
        $("query").focus();
      });
      actions.append(see);
    }
    saved(actions,entry.urls,"answer.png",lang("Grid ↓","原格 ↓"),data.png,"image/png");""",
    )
    a = 'picture(d, data.sheet, "Address sheet");'
    insert(
        a,
        a
        + '\n        saved(d,entry.urls,"reference.png",lang("Reference page ↓","参考页 ↓"),data.sheet,"image/png");',
    )
    a = "if (data.size) use(actions, data.stream);"
    insert(
        a,
        a
        + """
    if (data.drawings) {
      const study = node("button", "inspect-marks", lang("Ask about these drawings", "追问字形"));
      study.type = "button";
      study.onclick = () => run(async () => {
        await put({kind:"glyphs", value:data.drawings});
        if (ui.question) await put(null,"question");
        ui.arm = "observe";
        $("query").value = "";
        $("follow").checked = false;
        mode("ask");
        $("query").focus();
      });
      actions.append(study);
      saved(actions,entry.urls,"drawings.eqg",lang("Drawings ↓","字形 ↓"),
        data.drawings,"application/octet-stream");
    }""",
    )
    a = "if (data.text) {"
    insert(
        a,
        """if (data.witness) {
      const more = node("details"), title=node("summary","",lang("Marks seen by the reader","模型看到的字形"));
      more.append(title);
      picture(more,data.witness,"Visual input");
      main.append(more);
    }
    """
        + a,
    )
    a = '$("sightbox").hidden = !ask;'
    insert(a, '$("sightbox").hidden = !ask || ui.arm === "observe";')
    a = ': (ui.arm === "original" ? "" : ui.arm + " · ") +'
    insert(
        a,
        """: ui.arm === "observe" ? lang("Return the source marks with a new answer. Select up to 64 marks.",
      "保留原样字形并回答。最多可选 64 个字形。")
      """
        + a,
    )
    a = 'const time = data.seconds.toFixed(2) + " s";'
    insert(
        a,
        a
        + """
  if (data.trace?.method?.selection) {
    top.firstChild.textContent += data.trace.method.selection.plane ? " → Plane" : " → Original";
  }""",
    )
    a = '$("detach").hidden = $("sheet").hidden = $("save_source").hidden = !page;'
    insert(a, a + '\n  $("open-tray").hidden = !ui.source?.n;')
    return body.encode() + b"\n" + (ui.UI / "tray.js").read_bytes()


class Writers:
    """One shared frozen stack. Attach an immutable visual field for one turn."""

    def __init__(self, app):
        card = read_card(CARD, RELEASE)
        if card["runtime"] != sha256(Path(v.__file__).read_bytes()).hexdigest():
            raise ValueError("Unexpected visual memory implementation")
        if (
            card["backbone"] != app.about["backbone"]
            or card["revision"] != app.about["revision"]
        ):
            raise ValueError("Wrong shared visual model")
        forecast = card["forecast"]
        if not (
            forecast["runtime"] == sha256(Path(span.__file__).read_bytes()).hexdigest()
            and forecast["plane"] == recipes.ROTATIONS["plane"]
            and forecast["origin"] == recipes.gain_release.ORIGIN
            and forecast["coefficients"] == span.PARAMETERS
            and forecast["adaptive"] == span.PARAMETERS + rotation.COUNT
        ):
            raise ValueError("Unexpected forecast release")
        self.app = app
        self.pins = {k: r["weights"] for k, r in card["models"].items()}
        self.pins["line"] = forecast["weights"]
        self._units = {}

    @property
    def about(self):
        return dict(
            self.app.about,
            visible_memory=dict(self.pins),
            coefficients_per_memory=v.COUNT,
            forecast_and_plane=span.PARAMETERS + rotation.COUNT,
            memories_loaded=sorted(self._units),
        )

    def get(self, arm):
        if arm not in self.pins:
            raise ValueError("Unknown visual memory")
        if arm not in self._units:
            device = self.app._gate.base.net.lm_head.weight.device
            with torch.inference_mode(False), torch.no_grad():
                if arm == "line":
                    plane = rotation.read(
                        "plane",
                        digest=recipes.ROTATIONS["plane"],
                        file=ROOT.parent / "reading-rotation" / "plane.safetensors",
                    )
                    weights = span.read(
                        "line",
                        self.pins[arm],
                        device,
                        file=ROOT.parent / "writing-span" / "line.safetensors",
                    )
                    self._units[arm] = span.Line(plane.to(device), weights)
                else:
                    self._units[arm] = v.read(
                        arm, self.pins[arm], device, ROOT / (arm + ".safetensors")
                    )
        return self._units[arm]

    @contextmanager
    def field(self, arm):
        if arm not in v.ARMS:
            raise ValueError("Unknown visual value field")
        with self.app._gate.turn():
            reader = self.app._gate.base
            memory = self.get(arm)

            def snapshot():
                return (
                    recipes.identity(self.app, "original"),
                    arm,
                    self.pins[arm],
                    recipes._versions(memory),
                )

            key = snapshot()
            with memory.apply_to(reader.net.model):
                yield reader, key
            if snapshot() != key:
                raise RuntimeError("Weights changed while reading")

    def forecast(self, question, *, page, history, follow, **options):
        # The first prefill must see the complete question. In particular, a
        # cached prefix for the page alone would forecast from the wrong state.
        with self.app._gate.turn():
            reader = self.app._gate.base
            unit = self.get("line")

            def stamp():
                return (
                    recipes.identity(self.app, "original"),
                    self.pins["line"],
                    recipes._versions(unit.plane),
                    tuple(
                        (id(x), x.data_ptr(), x._version)
                        for x in (unit.weights, *unit.maps)
                    ),
                )

            key = stamp()
            session = speech.Dialogue(reader)
            model = reader.net.model
            with torch.inference_mode():
                if follow:
                    if key != history.key:
                        raise ValueError("The model has changed. Start a new reading.")
                    session.page, session.history, score, enabled = history.state
                    scope = unit.plane.apply_to(model) if enabled else nullcontext()
                    with scope:
                        item = session.ask(question, follow=True, **options)
                else:
                    if (
                        gain.identity(gain.snapshot(model))
                        != recipes.gain_release.ORIGIN
                    ):
                        raise ValueError("Unexpected base weights")
                    with unit.apply_to(model) as decision:
                        item = session.ask(question, page=page, **options)
                    (report,) = decision.report()
                    score, enabled = report["line"], report["plane"]
            if stamp() != key:
                raise RuntimeError("Changed reading forecast")
            item.plan["selection"] = dict(
                estimate=score,
                threshold=0.5,
                plane=enabled,
                retained=follow,
                plane_sha256=recipes.ROTATIONS["plane"],
                forecast_sha256=self.pins["line"],
            )
            state = None
            if session.history is not None:
                state = History(
                    "line", key, (session.page, session.history, score, enabled)
                )
            return item, state

    def ask(
        self,
        arm,
        question,
        *,
        history=None,
        follow=False,
        page=None,
        sight=True,
        limit=192,
        before_feedback=None,
    ):
        if follow and (history is None or history.arm != arm or page is not None):
            raise ValueError("Resume the same writer without replacing the page")
        if arm == "line":
            return self.forecast(
                question,
                page=page,
                history=history,
                follow=follow,
                mode="whole",
                sight=sight,
                limit=limit,
                before_feedback=before_feedback,
            )
        with self.field(arm) as (reader, key):
            # Use the complete cache only when the exact backbone and update match.
            notebook = reading_notebook.Notebook(reader)
            if follow:
                if key != history.key:
                    raise ValueError(
                        "The model has changed. Start a fresh conversation."
                    )
                notebook._state = history.state
            item = notebook.ask(
                question,
                mode="whole",
                follow=follow,
                page=page,
                sight=sight,
                limit=limit,
                before_feedback=before_feedback,
            )
            state = (
                History(arm, key, notebook._state)
                if notebook.history is not None
                else None
            )
        return item, state

    def issue(
        self,
        arm,
        request,
        *,
        page=None,
        limit=192,
        sight=True,
        mode="ask",
        caption="horizontal",
    ):
        if mode == "ask":
            info, files = self._issue(arm, request, page=page, limit=limit, sight=sight)
        else:
            if not sight or arm not in ("original", "ink"):
                raise ValueError("Illustration and location use a printed question")
            info, files = base.issue(
                self.app,
                request,
                page=page,
                limit=limit,
                arm=arm,
                mode=mode,
                caption=caption,
            )
            if mode == "illustrate" and info.get("answer"):
                # Preserve the source sheet separately from the image of the answer.
                files["reference.png"] = files.pop("sheet.png")
                info["files"]["reference.png"] = info["files"].pop("sheet.png")
                aligned = info["answer"]["aligned"]
                if 0 < len(aligned) <= visible.MAX_CELLS:
                    raw = citations(files["answer.eqg"], aligned)
                    files["drawings.eqg"] = raw
                    info["files"]["drawings.eqg"] = sha256(raw).hexdigest()
        if "answer.eqg" in files and "sheet.png" not in files:
            view = paragraph(files["answer.eqg"])
            if view is not None:
                for name, data in zip(("sheet.png", "cuts.json"), view, strict=True):
                    files[name] = data
                    info["files"][name] = sha256(data).hexdigest()
        return info, files

    def _issue(self, arm, request, *, page=None, limit=192, sight=True):
        if arm == "observe":
            if not sight:
                raise ValueError("Observations use a printed question")
            return observe(self.app, page, request, limit)[:2]
        if arm not in EXTRA:
            return base.issue(
                self.app, request, page=page, sight=sight, arm=arm, limit=limit
            )
        item, _ = self.ask(arm, request, page=page, sight=sight, limit=limit)
        info, files = item.export()
        files["answer.png"], info["boxes"] = reading_edition.printed(
            item.reply.answer.displayed
        )
        info.update(
            writer=arm,
            operation="ask",
            version="visual-memory/1",
            system=metadata(self.app.about, arm, self.pins[arm]),
            files={k: sha256(b).hexdigest() for k, b in files.items()},
        )
        info["model"] = metadata(info["model"], arm, self.pins[arm])
        return info, files


class History:
    def __init__(self, arm, key, state):
        self.arm, self.key, self.state = arm, key, state


class Tab(ui.Tab):
    def __init__(self, extras):
        super().__init__(extras.app)
        self.extras = extras

    def act(self, msg, send):
        if msg["op"] in ("browse_cells", "assemble"):
            return glyph_tray.reply(self, msg)
        item = self._read(msg, send)
        answer = item.get("answer")
        if answer and answer.get("stream"):
            view = paragraph(b64decode(answer["stream"], validate=True))
            if view is not None:
                answer.update(paragraph=ui.encoded(view[0]), cuts=ui.encoded(view[1]))
        return item

    def _read(self, msg, send):
        arm = msg.get("arm")
        shared = arm in getattr(self.extras, "compiled_arms", ())
        if msg["op"] != "write" or (
            arm not in EXTENSIONS and not (shared and msg.get("mode", "ask") == "ask")
        ):
            item = super().act(msg, send)
            if msg["op"] == "write" and msg.get("mode") == "illustrate":
                answer = item["answer"]
                if 0 < len(answer.get("aligned", [])) <= visible.MAX_CELLS:
                    raw = citations(
                        b64decode(answer["stream"], validate=True), answer["aligned"]
                    )
                    answer["drawings"] = ui.encoded(raw)
            return item
        if msg.get("tab") != self.token or msg.get("version") != self.epoch:
            raise ValueError("This page has changed. Open the current one again.")
        if (
            set(msg)
            - {
                "op",
                "tab",
                "version",
                "input",
                "caption",
                "mode",
                "follow",
                "arm",
                "sight",
                "limit",
                "shelf",
                "labels",
            }
            or {"input", "caption"} <= msg.keys()
        ):
            raise ValueError("Supply one question")
        if msg.get("mode", "ask") != "ask" or workspace.flag(msg, "shelf"):
            raise ValueError("Visual memory is available in Ask")
        follow = workspace.flag(msg, "follow")
        sight = workspace.flag(msg, "sight")
        started = monotonic()
        question = ui.reading_desk.question(self, msg)
        send(dict(event="reading", question=ui.sightline_room.describe(question)))
        first = None

        def report(i, stroke):
            nonlocal first
            if first is None:
                first = monotonic() - started
            send(
                dict(
                    event="mark",
                    index=i,
                    count=len(stroke.surface),
                    boundary=stroke.boundary,
                    png=ui.encoded(exchange.preview(stroke.surface))
                    if len(stroke.surface)
                    else None,
                )
            )

        if arm == "observe":
            if follow:
                raise ValueError("Study the returned drawings in a new turn")
            meta, files, entry = observe(
                self.extras.app,
                self.slot["page"],
                question,
                msg.get("limit", 192),
                report,
            )
            response = dict(
                stream=ui.encoded(files["answer.eqg"]),
                png=ui.encoded(files["answer.png"]),
                witness=ui.encoded(files["observed.png"]),
                drawings=ui.encoded(files["prefix.eqg"]),
                text=entry.words.text,
                size=len(entry.packet.ink),
                count=len(entry.words.feedback),
                hash=entry.packet.ink.fingerprint,
                complete=meta["complete"],
                stop=entry.words.stop,
                route="observe",
                trace=dict(boxes=meta["answer_boxes"], method=meta, arm=arm),
            )
            state = None
        else:
            item, state = self.extras.ask(
                arm,
                question,
                history=self._fitted,
                follow=follow,
                page=None if follow else self.slot["page"],
                sight=sight,
                limit=msg.get("limit", 192),
                before_feedback=report,
            )
            result = item.reply
            response = ui.written(result.answer)
            response["route"] = item.plan["route"]
            response["trace"].update(
                method=item.plan,
                source=result.mode,
                grids=result.grids,
                positions=result.turn.result.prompt_positions,
                reused=result.turn.result.reused,
                arm=arm,
                sha256=self.extras.pins.get(arm),
                execution="shared" if shared else "ordinary",
            )
        self.chat.close()
        self.reply = None
        self._fitted = state
        self.slot["question"] = question
        self.epoch += 1
        return self.state() | dict(
            answer=dict(
                response,
                seconds=monotonic() - started,
                first=first,
                mode="ask",
                arm=arm,
            )
        )


def shell():
    page = (ui.UI / "index.html").read_text()
    start = '<select id="arm">'
    if page.count(start) != 1:
        raise RuntimeError("Unexpected reader interface")

    def option(k):
        if k == "observe":
            return '<option value="observe" data-zh="保留并观察字形">Quote and describe marks</option>'
        return f'<option value="{k}" data-zh="{k.title()} · 实验">{k.title()} · experimental</option>'

    at = page.index("</select>", page.index(start))
    page = page[:at] + "".join(map(option, EXTENSIONS)) + page[at:]
    control = '<button type="button" id="open-tray" hidden data-zh="查看字形">Open glyphs</button>'
    where = '<button type="button" id="save_source"'
    if page.count(where) != 1 or page.count("</body>") != 1:
        raise RuntimeError("Reader controls do not match this installation")
    return (
        page.replace(where, control + where)
        .replace("</body>", (ui.UI / "tray.html").read_text() + "</body>")
        .encode()
    )


class Handler(ui.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        if self.path.partition("?")[0] == "/reader.css":
            data = (
                (ui.UI / "reader.css").read_bytes()
                + b"\n"
                + (ui.UI / "tray.css").read_bytes()
            )
            self.begin(200, "text/css", len(data))
            self.wfile.write(data)
            return
        if self.path.partition("?")[0] == "/reader.js":
            data = scripts()
            self.begin(200, "text/javascript", len(data))
            self.wfile.write(data)
            return
        if self.path.partition("?")[0] != "/":
            return super().do_GET()
        body = shell()
        self.begin(200, "text/html", len(body))
        self.wfile.write(body)


class Room(ui.Room):
    def __init__(self, extras, port=8198):
        super().__init__(extras.app, port)
        self.extras = extras
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        if msg["op"] != "hello":
            return super().dispatch(key, msg, send)
        with self.lock:
            for old, (stamp, t) in list(self.tabs.items()):
                if old == key or monotonic() - stamp > 1200:
                    self.tabs.pop(old)[1].close()
            while len(self.tabs) >= 2:
                self.tabs.popitem(last=False)[1][1].close()
            tab = Tab(self.extras)
            self.tabs[key] = (monotonic(), tab)
            return tab.state() | dict(model=self.extras.about)


def parse(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--ask")
    task.add_argument("--serve", action="store_true")
    kinds = ("text", "tokens", "image", "glyphs", "layout")
    parser.add_argument("--kind", choices=kinds, default="text")
    parser.add_argument("--page-kind", choices=kinds, default="image")
    parser.add_argument("--page")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--device", choices=("0", "1"), default="0")
    parser.add_argument("--folder", type=Path)
    parser.add_argument(
        "--compiled",
        action="store_true",
        help="Use one recurrent GPU program for Original, Level and Detail in Ask (server only, RTX 4090 D)",
    )
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument(
        "--mode", choices=("ask", "illustrate", "evidence"), default="ask"
    )
    parser.add_argument(
        "--shelf",
        action="store_true",
        help="Open a licensed local book index for illustrations",
    )
    parser.add_argument(
        "--columns",
        choices=("auto", "off", "required"),
        default="auto",
        help="Load the historical column camera when available",
    )
    parser.add_argument(
        "--caption",
        choices=("horizontal", "spelling"),
        default="horizontal",
        help="For a photographed historical table in Illustrate",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--readback", action="store_true")
    a = parser.parse_args(args)
    if a.compiled and not a.serve:
        parser.error(
            "Use --compiled with --serve to amortize recording over many turns"
        )
    if a.serve:
        if (
            a.kind != "text"
            or a.page_kind != "image"
            or a.readback
            or a.mode != "ask"
            or a.caption != "horizontal"
            or any(v is not None for v in (a.page, a.arm, a.out, a.limit))
        ):
            parser.error("Start the service without a single question or writer")
        if a.port is not None and not 0 <= a.port <= 65535:
            parser.error("Invalid port")
    else:
        if a.out is None or a.out.exists() or a.port is not None:
            parser.error("Choose a fresh output directory and no port")
        if a.page is None and a.page_kind != "image":
            parser.error("Missing page")
        if a.limit is not None and not 1 <= a.limit <= 512:
            parser.error("Use 1 to 512 steps")
        if a.readback and a.mode != "ask":
            parser.error("--readback applies only to Ask")
        if a.shelf and (a.mode != "illustrate" or a.page is not None):
            parser.error("Open the local shelf in Illustrate without a separate page")
        if a.caption != "horizontal" and (a.mode != "illustrate" or a.page is None):
            parser.error("Caption spelling requires a photographed table in Illustrate")
        if a.mode == "illustrate" and a.arm not in (None, "original", "ink"):
            parser.error("Use original or ink for illustration")
        if a.mode == "evidence" and (
            a.page is None or a.arm not in (None, "ink") or a.limit is not None
        ):
            parser.error(
                "Evidence needs a page. It uses the Ink writer with a fixed limit"
            )
        a.arm = a.arm or ("ink" if a.mode == "evidence" else "original")
        if a.arm == "observe" and (a.page is None or a.readback):
            parser.error("Observe needs a source (--page) and a visible question")
        a.request = exchange.read(a.kind, a.ask)
        if a.page is not None:
            a.page = exchange.read(a.page_kind, a.page)
    return a


def main(argv=None):
    a = parse(argv)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    read_card(CARD, RELEASE)
    with base.opened(a.device, a.folder, shelf=a.shelf, columns=a.columns) as r:
        app = Writers(r)
        if a.serve:
            if a.compiled:
                from .compiled_ink import Compiled

                app = Compiled(app)
            with Room(app, 8198 if a.port is None else a.port) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            info, files = app.issue(
                a.arm,
                a.request,
                page=a.page,
                limit=a.limit or 192,
                sight=not a.readback,
                mode=a.mode,
                caption=a.caption,
            )
            exchange.save(a.out, info, files)
            print(
                json.dumps(
                    {
                        k: info[k]
                        for k in ("writer", "status", "stop", "text", "complete")
                        if k in info
                    },
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
