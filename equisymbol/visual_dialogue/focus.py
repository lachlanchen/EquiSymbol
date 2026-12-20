"""Ask an illustrated book by typing, sending a picture or returning its glyphs."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter
from radial.stream_folio import png
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import reference, subject, library, inline, exchange, session, prompt, volume

PUBLIC = volume.BASE / "evidence/stream-v1/visual-focus"


def verified(filename, expected=None):
    raw = (PUBLIC / filename).read_bytes()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError("Different optical release")
    return json.loads(raw)


@dataclass(frozen=True)
class Reading(reference.Consultation):
    point: subject.Point | None = None

    def export(self, about):
        record, assets = super().export(about)
        pos = self.point
        if pos is not None:
            record["focus"] = dict(
                **pos.record(), used=isinstance(self.title, subject.Head)
            )
            if pos.crop:
                # Keep the ink even if there is no corresponding character code.
                assets["focus.png"] = png(pos.crop.original())
                assets["focus.eqg"] = Carrier.make(lexicon(), pos.stream).payload
                record["files"] = {k: sha256(b).hexdigest() for k, b in assets.items()}
        return record, assets


class Focused(reference.Reader):
    """Borrow a loaded book and trunk. The original owner manages their lifetime."""

    def __init__(self, parent, locator, metadata):
        about = dict(parent.about, focus=metadata)
        about["extra_parameters"] += metadata["parameters"]
        super().__init__(parent.model, parent.book, parent.update, about, parent.writer)
        self.locator = locator

    @classmethod
    def load(cls, parent, result=None, *, experimental=False):
        score = verified("result.json", result)
        if not score["accepted"] and not experimental:
            raise ValueError("Unqualified visual address reader")
        spec = verified("fit.json", score["fit"])
        names = verified("alphabet.json", spec["alphabet"])
        if (
            names["source"] != spec["source"]
            or not parent.about["shelf"] == volume.DIGEST
        ):
            raise ValueError("Different base alphabet")
        if (
            parent.about["weights"]
            != json.loads(reference.RECEIPT.read_bytes())["weights"]
        ):
            raise ValueError("Restore the original illustrated update")
        eye = subject.Locator.restore(
            spec["weights"], names["shapes"], parent.model.trunk.device
        )
        return cls(
            parent,
            eye,
            dict(
                weights=spec["weights"],
                parameters=spec["parameters"],
                alphabet=names["shapes"],
                recommended=score["accepted"],
                fit=score["fit"],
            ),
        )

    def close(self):
        # The original owner closes all shelf files.
        pass

    def first(self, view):
        model = self.model
        pos = self.locator.read(view.picture)
        title = pos.title
        if title is None:
            (title,) = library.titles(
                model.trunk, model.proc, [view.plane], self.update
            )
        return pos, title

    def _consult(self, question, head_event, mark_event, intervene, mixed):
        start = perf_counter()
        m = self.model
        view = session.show(m.proc, m.detector, question, prompt.ASK)
        camera = perf_counter()
        pos, title = self.first(view)
        ready = perf_counter()
        page, status = library.read_page(self.book, title)
        if head_event:
            head_event(title, page, status)
        written = perf_counter()
        answer = None
        if page is not None:
            job = [(view.plane, library.photograph(m.proc, page), page)]
            if mixed:
                (answer,) = inline.generate(
                    m.trunk,
                    m.proc,
                    self.writer,
                    job,
                    before_feedback=mark_event,
                    intervene=intervene,
                )
            else:
                (answer,) = library.select(
                    m.trunk,
                    m.proc,
                    job,
                    self.update,
                    before_feedback=mark_event,
                    intervene=intervene,
                )
        end = perf_counter()
        return Reading(
            view,
            title,
            status,
            page,
            answer,
            dict(
                camera_s=camera - start,
                read_s=ready - camera,
                lookup_s=written - ready,
                write_s=end - written,
                total_s=end - start,
            ),
            mixed,
            pos,
        )


def main():
    from equisymbol.visual_reader import open_reader

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    ap.add_argument(
        "--as",
        choices=("text", "image", "tokens", "glyphs", "layout"),
        dest="kind",
        default="text",
    )
    ap.add_argument("--out")
    ap.add_argument("--expected")
    ap.add_argument(
        "--experimental",
        action="store_true",
        help="Allow a pointer that missed its release criteria",
    )
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--serve", type=int, metavar="PORT")
    args = ap.parse_args()
    if args.serve is not None:
        if (
            not 1024 <= args.serve <= 65535
            or args.question is not None
            or args.out
            or args.mixed
        ):
            ap.error("Specify a user port and no input in server mode")
        question = None
    else:
        if not args.question or not args.out:
            ap.error("Supply a question and a fresh --out directory")
        question = exchange.read(args.kind, args.question)
    with open_reader(args.device, books=True) as (model, parent):
        reader = Focused.load(parent, args.expected, experimental=args.experimental)
        if args.serve is not None:
            from .web import Studio

            with Studio(args.serve, model, library=reader) as srv:
                print(
                    f"http://127.0.0.1:{srv.server_port}/?sample=ox&lang=zh", flush=True
                )
                try:
                    srv.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        item = reader.consult(question, mixed=args.mixed)
        record, assets = item.export(reader.about)
        exchange.save(args.out, record, assets)
        print(
            json.dumps(
                dict(
                    headword=item.title.text,
                    method=item.title.stop,
                    box=item.point.box,
                    status=item.status,
                    stop=item.reply.stop if item.reply else None,
                    seconds=item.elapsed["total_s"],
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
