"""Return printed words and local picture addresses in a single stream.

The optional research weights are private. The same local language model
can immediately answer a second question given only the emitted originals.
"""

from __future__ import annotations
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

import cv2
import torch
from safetensors.torch import load

from . import ilm_memory, ilm_reader, visible_prefix
from .visual_dialogue import (
    exchange,
    glyph_citations,
    ink,
    inline,
    library,
    page_alphabet as alphabet,
    reading_edition as edition,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "evidence/stream-v1/page-alphabet"
LOCAL = ROOT / ".local/stream-v1/page-alphabet"
RECOUNT = "f2c0d6f3664bdb243039bd07d7a29a4c84d14cfd3cd9acbb037f673d9e15f8ab"
KINDS = ("text", "tokens", "image", "glyphs", "layout")


def checked(path, expected):
    if not expected:
        raise ValueError("First install the verified research release")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Release mismatch for {path.name}")
    return raw


def accepted(mode, pin=RECOUNT, root=REPORT):
    """Bind the experiment, closed predictions and fit in one direction."""
    if mode not in alphabet.MODES:
        raise ValueError("Choose a page or index alphabet")
    receipt = json.loads(checked(root / "recount.json", pin))
    if not (
        receipt["stage"] == "recount"
        and receipt["passed"] is True
        and receipt["logical"] == 3840
        and receipt["cases"] == 128
    ):
        raise ValueError("Incomplete evaluation")
    fit_path = root / ("fit-" + mode + ".json")
    fit = json.loads(
        checked(fit_path, receipt["bindings"][str(fit_path.relative_to(ROOT))])
    )
    if fit["stage"] != "fit-" + mode or fit["mode"] != mode:
        raise ValueError("Different alphabet")
    return fit


def to_reply(sheet, mixed, mode, ids):
    """An observed picture, its feedback address and the sheet must agree."""
    if len(mixed.path) != len(mixed.feedback):
        raise ArithmeticError("Missing feedback")
    citations = []
    for i, (stroke, action) in enumerate(zip(mixed.path, mixed.feedback, strict=True)):
        if stroke.boundary == "picture":
            if action not in ids.pictures:
                raise ArithmeticError("No picture feedback")
            citations.append((i, ids.pictures.index(action) + 1))
        elif action in ids.unused:
            raise ArithmeticError("Unobserved picture")
    reply = glyph_citations.Reply(mixed, mixed.feedback, tuple(citations), mode)
    edition.verify(sheet, reply)
    return reply


class Reader:
    """Attach the trained switch and the two pointer factors once per session."""

    def __init__(self, app, mode):
        spec = accepted(mode)
        state = load(checked(LOCAL / (mode + ".safetensors"), spec["weights"]))
        with app._gate.turn():
            net = app._gate.base.net
            model = alphabet.Writer(net, mode)
            model.load_state_dict(state, strict=True)
            if sum(p.numel() for p in model.parameters()) != spec["trainable"]:
                raise ArithmeticError("Changed network dimensions")
            self.model = (
                model.eval().requires_grad_(False).to(net.lm_head.weight.device)
            )
        self.app = app
        self.spec = spec

    @torch.inference_mode()
    def respond(
        self,
        request,
        *,
        page=None,
        shelf=False,
        caption="horizontal",
        limit=inline.LIMIT,
        before_feedback=None,
    ):
        app = self.app
        if shelf and (page is not None or app.library is None):
            raise ValueError("Open one available source")
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= inline.LIMIT
        ):
            raise ValueError("Choose 1 to 96 decisions")
        if caption not in ("horizontal", "spelling"):
            raise ValueError("Unknown caption")
        with app._gate.turn():
            t0 = monotonic()
            r = app._gate.base
            q = r.compose(request)
            image = edition.question(r.proc, q)
            t1 = monotonic()
            source = key = None
            if page is None:
                book = app.library if shelf else app._desk.book.book
                sheet, status, key = edition.open_entry(
                    r.net, r.proc, image, book, "fit" if shelf else "commons"
                )
            else:
                source = r.inspect(page)
                sheet = edition.scan(
                    source, app._desk.letters.detector, app.columns, view=caption
                )
                status = "opened"
            t2 = monotonic()
            reply = lost = None
            if sheet is not None:
                pixels = 0

                def observe(_, i, event):
                    nonlocal pixels
                    pixels += sum(g.width * g.height for g in event.surface.cells)
                    if pixels > ink.MAX_PIXELS:
                        raise ValueError("The response exceeds the glyph stream limit")
                    if before_feedback is not None:
                        before_feedback(i, event)

                photo = library.photograph(r.proc, sheet)
                (out,), (fallback,) = alphabet.generate(
                    r.net,
                    r.proc,
                    self.model,
                    [(image, photo, sheet)],
                    limit=limit,
                    before_feedback=observe,
                )
                lost = bool(fallback)
                reply = to_reply(sheet, out, self.model.mode, self.model.ids)
            costs = dict(question=t1 - t0, open=t2 - t1, write=monotonic() - t2)
            answer = edition.Answer(
                status, q, source, sheet, key, reply, self.model.mode, costs
            )
        return answer, lost

    def issue(self, request, *, follow=None, **kwargs):
        answer, lost = self.respond(request, **kwargs)
        info, files = archive(answer)
        counts = dict(
            self.app.about["components"], local_alphabet=self.spec["trainable"]
        )
        info.update(
            version="learned-marks/1",
            system=dict(
                self.app.about, components=counts, parameters=sum(counts.values())
            ),
            weights=self.spec["weights"],
            evaluation=RECOUNT,
            rank_fallback=lost,
            followup=None,
        )
        if follow is not None:
            if "drawings.eqg" not in files:
                info["followup"] = dict(
                    status="no_drawings"
                    if not (info["answer"] or {}).get("aligned")
                    else "too_many_drawings"
                )
            else:
                result = visible_prefix.follow(self.app, files["drawings.eqg"], follow)
                desc, extra = result.export()
                if extra["prefix.eqg"] != files["drawings.eqg"]:
                    raise ArithmeticError("Prefix mismatch")
                info["followup"] = dict(status="written", **desc)
                files.update({"followup/" + k: v for k, v in extra.items()})
        info["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
        return info, files


def archive(answer):
    info, files = answer.export()
    for k, item in (("question", answer.request), ("page", answer.source)):
        if item is not None:
            files.update({k + "/" + name: raw for name, raw in item.assets().items()})
    if info["answer"]:
        files["reference.png"] = files.pop("sheet.png")
        aligned = info["answer"]["aligned"]
        if 0 < len(aligned) <= visible_prefix.MAX_CELLS:
            files["drawings.eqg"] = ilm_memory.citations(files["answer.eqg"], aligned)
        layout = ilm_memory.paragraph(files["answer.eqg"])
        if layout is not None:
            files["sheet.png"], files["cuts.json"] = layout
    info["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    return info, files


def parse(argv):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--ask", required=True)
    p.add_argument("--kind", choices=KINDS, default="text")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--shelf", action="store_true")
    group.add_argument("--page")
    p.add_argument("--page-kind", choices=KINDS, default="image")
    p.add_argument(
        "--caption", choices=("horizontal", "spelling"), default="horizontal"
    )
    p.add_argument("--follow", help="Fresh question about the emitted pictures alone")
    p.add_argument("--arm", choices=alphabet.MODES, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=inline.LIMIT)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--folder", type=Path)
    a = p.parse_args(argv)
    if a.out.exists() or not 1 <= a.limit <= inline.LIMIT:
        p.error("Use a fresh output directory and 1 to 96 decisions")
    if a.page is None and a.page_kind != "image":
        p.error("Missing page")
    a.request = exchange.read(a.kind, a.ask)
    if a.page is not None:
        a.page = exchange.read(a.page_kind, a.page)
    if a.follow is not None and not a.follow.strip():
        p.error("Enter a second question or omit --follow")
    return a


def main(argv=None):
    opts = parse(argv)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    accepted(opts.arm)
    with ilm_reader.opened(opts.device, opts.folder, shelf=opts.shelf) as app:
        info, files = Reader(app, opts.arm).issue(
            opts.request,
            page=opts.page,
            shelf=opts.shelf,
            caption=opts.caption,
            limit=opts.limit,
            follow=opts.follow,
        )
    exchange.save(opts.out, info, files)
    fields = info["answer"] or {}
    print(
        json.dumps(
            dict(
                status=info["status"],
                text=fields.get("text"),
                stop=fields.get("stop"),
                folder=str(opts.out),
                followup=(info["followup"] or {}).get("status"),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
