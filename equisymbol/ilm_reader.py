"""Local visual language model with a single language stack and a writable picture font.

Run python -m equisymbol.ilm_reader --serve or supply --ask and --out.
"""

from __future__ import annotations
import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path

import cv2
import torch

from . import read_with_evidence, reading_desk, scan_alphabet, gain_release, read_gain
from .visual_dialogue import exchange, volume, reading_edition as edition


class Reader(read_with_evidence.Reader):
    """The 8B writer, its trained visual heads and one optional local reference."""

    def __init__(self, engine, device, *, columns=None, library=None):
        self.columns = columns
        self.library = library
        super().__init__(engine, device)

    @property
    def about(self):
        info = super().about
        counts = dict(info["components"])
        if self.columns is not None:
            counts["column_camera"] = self.columns.parameters
        return dict(
            info,
            components=counts,
            parameters=sum(counts.values()),
            operation="read, answer and quote original shapes",
            camera=self.columns is not None,
            shelf=self.library is not None,
            picture_limit=volume.MAX_COUNT,
            alternate_gain_sha256=gain_release.SHA256,
        )

    def write(
        self,
        *parts,
        page=None,
        sight=True,
        limit=192,
        arm="original",
        before_feedback=None,
    ):
        """A fresh visual turn, with optional weight selection scoped to this call."""
        if arm not in ("original", "gain", "ink"):
            raise ValueError("Unknown writer")
        with self._gate.turn(ink=arm == "ink"):
            parent = self._ink if arm == "ink" else self._gate.base
            active = (
                read_gain.adapted(parent, gain_release.SHA256, gain_release.ORIGIN)
                if arm == "gain"
                else nullcontext(parent)
            )
            with active as model:
                return model.read(
                    *parts,
                    page=page,
                    sight=sight,
                    limit=limit,
                    before_feedback=before_feedback,
                )

    def illustrate(
        self,
        *parts,
        page=None,
        shelf=False,
        caption="horizontal",
        arm="original",
        limit=192,
        before_feedback=None,
    ):
        """Print a question to the eye and let the writer use local picture addresses."""
        if arm not in ("original", "ink"):
            raise ValueError("The illustrated reader supports original and ink")
        if caption not in ("horizontal", "spelling"):
            raise ValueError("Unknown caption treatment")
        if not isinstance(shelf, bool) or (page is not None and shelf):
            raise ValueError("Open one source")
        if shelf and self.library is None:
            raise ValueError("This copy has no private reference shelf")
        with self._gate.turn():
            r = self._gate.base
            question = r.compose(*parts)
            if page is None:
                label = "fit" if shelf else "commons"
                book = self.library if shelf else self._desk.book.book
                source = None
            else:
                source = r.inspect(page)
                label, book = "page", None
            return edition.issue(
                r,
                question,
                source,
                self._desk.letters.detector,
                self.columns,
                book=book,
                edition=label,
                view=caption,
                limit=limit,
                delta=self._gate.delta if arm == "ink" else None,
                before_feedback=before_feedback,
            )


@contextmanager
def opened(device="0", folder=None, *, shelf=False, columns="auto"):
    """One resident model even when alternating between text and picture modes."""
    if columns not in ("auto", "required", "off"):
        raise ValueError("Choose an available camera mode")
    if device not in ("0", "1", "cpu"):
        raise ValueError("Choose a local device")
    camera = None
    if columns != "off":
        try:
            camera = scan_alphabet.Camera.load(recognize=True)
        except FileNotFoundError:
            if columns == "required":
                raise
    with volume.library() if shelf else nullcontext() as book:
        with reading_desk.opened(device, folder) as base:
            yield Reader(
                base,
                "cpu" if device == "cpu" else "cuda:" + device,
                columns=camera,
                library=book,
            )


def issue(
    reader,
    request,
    *,
    page=None,
    mode="ask",
    arm="original",
    limit=192,
    sight=True,
    caption="horizontal",
):
    if mode == "illustrate":
        ans = reader.illustrate(
            request,
            page=page,
            shelf=page is None and reader.library is not None,
            arm=arm,
            caption=caption,
            limit=limit,
        )
        info, data = ans.export()
        for key, item in (("question", ans.request), ("page", ans.source)):
            if item is not None:
                data.update({key + "/" + k: v for k, v in item.assets().items()})
        fields = info["answer"] or {}
        info.update(
            stop=fields.get("stop"),
            text=fields.get("text"),
            complete=fields.get("complete", False),
        )
    elif mode == "evidence":
        if page is None or arm != "ink":
            raise ValueError("Evidence needs a source page and the ink writer")
        result = reader.evidence(request, page=page)
        info, data = result.export()
    elif mode == "ask":
        result = reader.write(request, page=page, sight=sight, arm=arm, limit=limit)
        info, data = result.export()
        data["answer.png"], info["boxes"] = edition.printed(result.answer.displayed)
    else:
        raise ValueError("Unknown operation")
    info.update(
        version="reading-edition/1",
        operation=mode,
        writer=arm,
        system=reader.about,
        files={k: sha256(v).hexdigest() for k, v in data.items()},
    )
    return info, data


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    req = p.add_mutually_exclusive_group(required=True)
    req.add_argument("--serve", action="store_true")
    req.add_argument("--ask", help="Question or file named by --kind")
    kinds = ("text", "tokens", "image", "glyphs", "layout")
    p.add_argument("--kind", choices=kinds, default="text")
    p.add_argument("--page", help="An optional source, separate from the question")
    p.add_argument("--page-kind", choices=kinds, default="image")
    p.add_argument("--mode", choices=("ask", "illustrate", "evidence"), default="ask")
    p.add_argument(
        "--readback",
        action="store_true",
        help="Allow exact known glyphs to enter through the language vocabulary",
    )
    p.add_argument("--arm", choices=("original", "ink", "gain"))
    p.add_argument(
        "--caption", choices=("horizontal", "spelling"), default="horizontal"
    )
    p.add_argument(
        "--columns",
        choices=("auto", "required", "off"),
        default="auto",
        help="Load the optional historical book camera when available",
    )
    p.add_argument(
        "--shelf",
        action="store_true",
        help="Also open the private local book index, where licensed",
    )
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--folder", type=Path)
    p.add_argument("--out", type=Path, help="A fresh directory")
    p.add_argument("--limit", type=int)
    p.add_argument("--port", type=int)
    a = p.parse_args(argv)
    if a.serve:
        if (
            a.page is not None
            or a.arm
            or a.out is not None
            or a.limit is not None
            or a.kind != "text"
            or a.mode != "ask"
            or a.readback
        ):
            p.error("Choose interactive reading or a single request")
        if a.port is not None and not 0 <= a.port <= 65535:
            p.error("Invalid port")
    else:
        if a.out is None or a.out.exists() or a.port is not None:
            p.error("Supply --out with a fresh directory and no port")
        if a.readback and a.mode != "ask":
            p.error("--readback applies to ordinary reading")
        if a.mode == "illustrate" and a.arm == "gain":
            p.error("Use original or ink for drawings")
        if a.mode == "evidence" and (
            a.page is None or a.arm not in (None, "ink") or a.limit is not None
        ):
            p.error("Evidence needs a page and uses a fixed ink writer and limit")
        if a.page is None and a.page_kind != "image":
            p.error("Missing page")
        if a.limit is not None and not 1 <= a.limit <= 512:
            p.error("Set a limit of 1 to 512")
        a.arm = a.arm or ("ink" if a.mode == "evidence" else "original")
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
    with opened(a.device, a.folder, shelf=a.shelf, columns=a.columns) as r:
        if a.serve:
            from .ilm_room import Room

            with Room(r, a.port if a.port is not None else 8198) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        info, files = issue(
            r,
            a.request,
            page=a.page,
            mode=a.mode,
            arm=a.arm,
            sight=not a.readback,
            caption=a.caption,
            limit=a.limit or 192,
        )
        exchange.save(a.out, info, files)
        summary = {
            key: info[key]
            for key in ("writer", "operation", "status", "stop", "text", "complete")
            if key in info
        }
        summary.update(files={k: str(a.out / k) for k in files})
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
