"""Read a question in print. Check visual evidence before replacing the proposed heading."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from . import exchange, focus, library, subject, verify_name, volume


DECISION = "af3cbf9d5f3d2b15a013f52833c470974a153a8046621a2f3695007a2e6a970a"
DIAGNOSIS = "7531737c7654a3a7c2f754479c7cb5d3682ea6b4db4dd18e4b89ead3550413d6"
RELEASE = volume.BASE / "evidence/stream-v1/verified-heading/result.json"


@dataclass(frozen=True)
class EvidencePoint(subject.Point):
    generated: str
    finished: bool
    evidence: verify_name.Evidence

    def record(self):
        return dict(
            super().record(),
            generated=self.generated,
            complete=self.finished,
            verification=asdict(self.evidence),
        )


class Verified(focus.Focused):
    @classmethod
    def load(cls, parent):
        raw = RELEASE.read_bytes()
        if sha256(raw).hexdigest() != DECISION or not json.loads(raw)["accepted"]:
            raise ValueError("No verified heading release")
        book = super().load(parent, DIAGNOSIS, experimental=True)
        about = book.about["focus"]
        if about["fit"] != json.loads(raw)["fit"]:
            raise ValueError("Locator differs from verified release")
        about.update(
            recommended=True,
            policy="whole heading",
            decision=DECISION,
            applies_to="dictionary photographs in the two supported typefaces",
        )
        return book

    def first(self, view):
        model = self.model
        pos = self.locator.read(view.picture)
        (text,) = library.titles(model.trunk, model.proc, [view.plane], self.update)
        decision = verify_name.choose(
            view.picture,
            text.text,
            text.complete,
            pos.match.title if pos.match else None,
        )
        info = EvidencePoint(
            pos.where, pos.box, pos.crop, pos.match, text.text, text.complete, decision
        )
        if decision.route == "point":
            return info, info.title
        return info, text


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
        reader = Verified.load(parent)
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
