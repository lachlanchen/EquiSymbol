"""Return original ink from a vertical page, with the sign in the question supplied as pixels.

The @ placeholder marks where a visual atom enters the sentence. The network
selects the answer. No code points, boxes or page IDs are prediction targets.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import argparse
import cv2
import torch
from PIL import ImageOps
from safetensors.torch import load_file

from .stream_atlas import measure
from .stream_codec import V
from .stream_compact_words import CARD, INT8, VISUAL
from .stream_exchange import dumps, loads
from .stream_folio import Folio, Glyph, png
from .stream_local_words import Line, realize
from .stream_manuscript import Manuscript, PictureLine
from .stream_mixed_writer import Replay, HERE, AGENT, Model, file_hash, Offset, Decoder
from .stream_neighbor import packet, pack, PageReader, ACTIONS
from .stream_routed_writer import NATIVE, RoutedWriter, RoutedAnswer, evidence, optical
from .stream_vision import image_from

LOCAL = Path(".local/stream-v1/ancient/manuscripts")
PUBLIC = Path("evidence/stream-v1/ancient/manuscripts")
POLICY = "56191446a85adef9eaeaf866c4c37b814c23a7d033a2e13a4fb6c5bda8b48446"
EYE = "1ff4505cfd8c8efe185610a9e0c5943b33810db52b1a05c0db17c61057925485"
READ = "5c7a4ff7e562d0f9b26d4bba26f65006d15bfff3926565341dd60b57e5846ba6"
HEAD = "2749dcbdecb268ceeac837e99f415afb2ae25a505a9f29d313f3c556a5cdbcce"


def pinned(path, expected):
    if file_hash(path) != expected:
        raise ValueError("Unverified page asset")
    return path


def insert(joint, text, image):
    """Replace a single inline visual atom. No parsing of the surrounding words."""
    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError("Use a short question with a single @")
    pieces = text.replace("\ufffc", "@").split("@")
    if len(pieces) != 2:
        raise ValueError("Place one @ where the picture goes")
    if not isinstance(image, Glyph):
        image = Glyph.from_image(ImageOps.exif_transpose(image_from(image)))
    if joint.known(image) is not None:
        raise ValueError("An exact spelling tile is text. Use a photograph or the typed sign option")
    return Line((pieces[0], 0, pieces[1])).render(joint.alphabet.spelling, lambda _: image)


def typed(joint, sign):
    if not isinstance(sign, str) or len(sign) != 1 or sign.isspace():
        raise ValueError("Choose one visible printed character")
    cell = joint.alphabet.spelling.cell(sign)
    if joint.known(cell) != sign:
        raise ValueError("No standard print image. Supply the sign as ink")
    return Glyph.from_image(ImageOps.expand(cell.original(), 1, "white"))


def select(page, slot):
    if not isinstance(slot, int) or isinstance(slot, bool) or not 0 <= slot < len(page):
        raise ValueError("Unknown visual position")
    return page.cells[slot].anonymous()


def locations(line):
    """Serialize position data separately. The model never sees these numbers."""
    return [
        dict(index=i, rect=x.rect, column=x.column, confidence=float(x.confidence))
        for i, x in enumerate(line.boxes)
    ]


@dataclass(frozen=True)
class PageAnswer(RoutedAnswer):
    count: int

    def positions(self):
        ids = [self.prompt[t] - V for t in self.occurrences[: self.count]]
        return tuple(tuple(i for i, k in enumerate(ids) if k == a) for a in self.result.addresses)

    def receipt(self, *, full=False):
        doc = super().receipt(full=full)
        doc.update(
            generator="EquiSymbol page",
            adapter=HEAD,
            page_size=self.count,
            page_positions=self.positions(),
        )
        return doc


class PageWriter:
    """Optional reader with its own small head on the shared language backbone."""

    @classmethod
    def attach(cls, agent, card, expected=VISUAL, *, root=HERE):
        if expected != VISUAL:
            raise ValueError("Require the verified visual model")
        return cls.from_routed(RoutedWriter.attach(agent, card, expected, root=root), root=root)

    @classmethod
    def from_routed(cls, base, *, root=HERE):
        pub = Path(root) / PUBLIC
        folder = Path(root) / LOCAL
        with base.guard:
            opt = json.loads(pinned(pub / "choice.json", POLICY).read_bytes())
            eyes = Manuscript.load(folder / "step-3072.safetensors", EYE, opt["policy"]["adapted"])
            fit = json.loads(pinned(pub / "context/displace.json", READ).read_bytes())
            if fit["weights"] != HEAD:
                raise ValueError("Mismatched page release")
            previous = base.decoder
            layer = PageReader(previous.net.cfg, shifted=True)
            layer.load_state_dict(
                load_file(pinned(folder / "context/displace.safetensors", HEAD)), strict=True
            )
            layer.to(previous.device).eval().requires_grad_(False)
            return cls(base, eyes, Decoder(previous.net, layer, previous.table))

    def __init__(self, base, detector, decoder):
        self.base, self.detector, self.decoder = base, detector, decoder
        self.joint = base.joint

    def read(self, picture):
        with self.base.guard:
            return self.detector(image_from(picture))

    @torch.inference_mode()
    def __call__(self, page, question, *, cue=None, limit=ACTIONS, edit=None, notify=None):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
            raise ValueError("Use 1 to 1024 actions")
        with self.base.guard:
            if isinstance(page, PictureLine):
                page = page.glyphs
            if not isinstance(page, Folio):
                page = self.read(page).glyphs
            if not page or len(page) >= self.decoder.net.cfg.context:
                raise ValueError("Supply a nonempty page within the context limit")
            if cue is not None:
                question = insert(self.joint, question, cue)
            if not isinstance(question, Folio) or not 0 < len(question) <= 4096:
                raise ValueError("Supply a picture in the question")
            request, bank, inputs = packet(self.joint, page, question)
            if len(request.positions) != len(page) + 1 or any(
                self.joint.known(g) is not None for g in page.cells
            ):
                raise ValueError("Use untranscribed page crops and a single question drawing")
            if len(request.prompt) + limit - 1 > self.decoder.net.cfg.context:
                raise ValueError("Not enough room for the question and reply")
            left, ink = measure(self.base.reader.model, bank, self.base.reader.views)
            left.masked_fill_(~torch.from_numpy(ink).to(left.device)[:, None], 0)
            right = optical(self.base.stem, bank, left.device)
            batch = pack([request], torch.cat((left, right), 1), self.base.gate)
            trace = evidence(batch.occurrences)
            log = Replay(self.joint, bank, notify)
            (actions,) = self.decoder.generate(
                batch, limit=limit, field=True, edit=edit, observe=log.observe, wire=log.echo
            )
            if tuple(x.action for x in log.state) != actions:
                raise RuntimeError("Output and feedback actions differ")
            return PageAnswer(
                realize(self.joint, bank, actions),
                bank,
                request.prompt,
                request.positions,
                tuple(log.state),
                inputs,
                tuple(map(bool, ink)),
                False,
                edit is not None,
                trace,
                len(page),
            )


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path, help="Vertical page image or untranscribed .eqg")
    parser.add_argument("--ask", help="Use @ for the query picture")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cue", type=Path, help="Image of a character, including unencoded shapes")
    group.add_argument("--typed", help="One sign printed in the native alphabet")
    group.add_argument("--at", type=int, help="Use a zero-based position from this or a second page")
    group.add_argument(
        "--question-ink", type=Path, help="An interleaved .eqg containing a query drawing"
    )
    parser.add_argument("--other", type=Path, help="Auto-cut a second page for --at")
    parser.add_argument("--offset", type=int, help="Change the first answer field at this occurrence")
    parser.add_argument("--nats", type=float)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.other and args.at is None:
        parser.error("Use --other with --at")
    if bool(args.ask) == bool(args.question_ink):
        parser.error("Use --ask with a cue, or --question-ink alone")
    if (args.offset is None) != (args.nats is None):
        parser.error("Supply --offset and --nats together")
    edit = Offset(args.offset, args.nats, step=0) if args.offset is not None else None
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, card = Model.load(
        HERE / (CARD if args.int8 else AGENT),
        expected=INT8 if args.int8 else NATIVE,
        basis="int8" if args.int8 else "direct",
        device="cpu",
        books=True,
        with_shelf=False,
    )
    try:
        writer = PageWriter.attach(model, card)
        joint = model.joint

        def take(path):
            return joint.read(loads(path.read_bytes(), joint)).cells

        def read(path):
            if path.suffix.lower() == ".eqg":
                return take(path), []
            view = writer.read(path.read_bytes())
            return view.glyphs, locations(view)

        page, marks = read(args.page)
        if args.question_ink:
            question = take(args.question_ink)
        else:
            if args.at is not None:
                cue = select(read(args.other)[0] if args.other else page, args.at)
            elif args.typed is not None:
                cue = typed(joint, args.typed)
            else:
                cue = args.cue.read_bytes()
            question = insert(joint, args.ask, cue)
        answer = writer(page, question, edit=edit)
        answer.write(args.out, joint)
        for name, f in (("page", page), ("question", question)):
            (args.out / (name + ".eqg")).write_bytes(dumps(joint.encode(f)))
        key = answer.source.cells[answer.prompt[answer.occurrences[-1]] - V]
        (args.out / "cue.png").write_bytes(png(key.original()))
        (args.out / "layout.json").write_text(
            json.dumps(
                dict(detector=EYE if marks else None, policy=POLICY if marks else None, positions=marks),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        print(
            json.dumps(
                dict(
                    page=len(page),
                    stop=answer.result.stop,
                    match=answer.matches[-1],
                    locations=answer.positions(),
                    output=answer.visual.fingerprint,
                    edited=answer.edited,
                )
            )
        )
    finally:
        model.close()


if __name__ == "__main__":
    cli()
