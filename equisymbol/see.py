"""Open two visual inputs and return the selected ink without a shared document.

With the installed Bound reader, an uncut image can supply either or both
arguments. Typed text, token sequences, edited glyph packets and isolated
pictures go through the corresponding visual inputs of the same reader.
"""

from __future__ import annotations
from pathlib import Path
from time import perf_counter

import torch

from . import read_articles as service
from . import visual_workspace as wire
from .visible_reply import Display, material

UI = Path(__file__).with_name("sight_ui")
SAMPLES = ("parcel", "train", "calendar", "umbrella")


class Pages:
    """Each call owns its page. No request may see or replace the editor's page."""

    def __init__(self, reader, *, editor=None):
        self.reader = reader
        self.editor = editor if editor is not None else reader

    @torch.inference_mode()
    def submit(self, data):
        if not isinstance(data, dict) or data.get("op") != "see":
            return self.editor.submit(data)
        if data.keys() != {"op", "source", "question"}:
            raise ValueError("Supply a page and a question together.")
        reader = self.reader
        with reader.lock:
            t = perf_counter()
            source = material(reader.joint, data["source"])
            page = reader.model.open(source)
            if not 1 <= len(page) <= wire.MAX_SIGNS:
                raise ValueError("Supply a shorter page of visible marks.")
            q = reader._ink(data["question"])
            if (
                not 1
                <= len(q)
                <= (256 if len(q) + len(page) > service.LIMIT else service.LIMIT)
            ):
                raise ValueError("Shorten the question for this page.")
            at = perf_counter()
            out = service.article_scale.ask(page, q, reader.vector)
            end = perf_counter()
            view = Display(reader.joint)
            view.add("question", q)
            if out["status"] == "ok":
                a, b = out["start"], out["end"]
                if (
                    not 0 <= a < b <= len(page)
                    or out["original"].strip_labels()
                    != page.slice(a, b, original=True).strip_labels()
                    or out["visual"].strip_labels() != page.slice(a, b).strip_labels()
                ):
                    raise ValueError("The evidence does not agree with the selection.")
                view.add("evidence", out["original"])
                view.add("answer", out["visual"])
            return view.seal(
                model=reader.info["digest"],
                marks=len(page),
                camera=page.camera,
                prepare_seconds=at - t,
                seconds=end - t,
                **{
                    k: out[k]
                    for k in (
                        "status",
                        "stop",
                        "start",
                        "end",
                        "locations",
                        "probability",
                        "windows",
                    )
                    if k in out
                },
            )


def attach(server, writing=False):
    for name, asset, mime in (
        ("/see", "index.html", "text/html"),
        ("/see.js", "app.js", "text/javascript"),
        ("/see.css", "style.css", "text/css"),
    ):
        raw = (UI / asset).read_bytes()
        if writing and name == "/see":
            raw = raw.replace(b'href="/write" hidden', b'href="/write"')
        server.files[name] = (raw, mime + "; charset=utf-8")
    for example in SAMPLES:
        for role, ext, mime in (
            ("page", "png", "image/png"),
            ("question", "jpg", "image/jpeg"),
        ):
            for number in (0, 1):
                path = f"{example}-{role}-{number}.{ext}"
                server.files["/see/" + path] = (
                    (UI / "examples" / path).read_bytes(),
                    mime,
                )
    if "/study" in server.files:
        original, mime = server.files["/study"]
        server.files["/study"] = (
            original.replace(b"<nav>", b'<nav><a href="/see">Two pictures</a>', 1),
            mime,
        )
    return server


def main(argv=None):
    parser = service.study.parser()
    parser.description = __doc__
    parser.add_argument("--writing-decision")
    parser.add_argument("--writing-interface")
    opt = parser.parse_args(argv)
    if opt.device != "cpu" or bool(opt.writing_decision) != bool(opt.writing_interface):
        parser.error("Use one CPU and specify both writing digests or neither.")
    if opt.writing_decision:
        from . import ink_studio

        binding = ink_studio.release(opt.writing_decision, opt.writing_interface)
    app = service.workspace(opt)
    try:
        editor = ink_studio.Workspace(app, binding) if opt.writing_decision else app
        with service.study.Desk(Pages(app, editor=editor), opt.port) as server:
            if opt.writing_decision:
                ink_studio.attach(server)
            attach(server, bool(opt.writing_decision))
            print(server.url + "/see", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
