"""Load a visual writer, continue an editable page or train on corrections.

Run 'python -m equisymbol.model --help' to write and
'python -m equisymbol.model teach --help' to continue training.
"""

from __future__ import annotations

from hashlib import sha256 as digest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from safetensors import safe_open, SafetensorError
from safetensors.torch import load_file
import torch

from radial.ilm import checkpoint, small_pen
from .continuation import Continuation, History
from .draft import Draft, MAX_BYTES
from .stream import compose, decode
from . import writer


def _layout(weights, pin):
    path = checkpoint._checked(weights, pin)
    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            head = checkpoint._head(keys)
            if "choose.weight" not in keys:
                raise ValueError("Writer is missing the action selector")
            shape = tuple(f.get_slice("choose.weight").get_shape())
    except SafetensorError as e:
        raise ValueError("Expected a visual writer checkpoint") from e
    if head == "shared" and shape == (5, small_pen.SETTINGS.width):
        return path, "small"
    if shape != (5, checkpoint.redraw.native.pen.Configuration().width):
        raise ValueError("Unsupported visual writer dimensions")
    return path, head


class _Compact(checkpoint.CheckpointPen):
    """Use the original architecture, without requiring research manifests."""

    def __init__(self, path, pin, *, device, projection):
        self.mode = "small"
        self.device = device
        self.digest = pin
        self.projection = projection
        self.reader = (
            None if projection is None else checkpoint._checked(projection, checkpoint.redraw.PAPER)
        )
        state = load_file(str(path), device="cpu")
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            bank = checkpoint.read_pictures(checkpoint.BANK, file=checkpoint.FILES / "paint.u8")
            model = small_pen.new_writer(bank)
            expected = model.state_dict()
            if state.keys() != expected.keys():
                raise ValueError("Missing or extra compact tensors")
            for name, t in state.items():
                target = expected[name]
                if t.shape != target.shape or t.dtype != target.dtype or not torch.isfinite(t).all():
                    raise ValueError(f"Unexpected shape, precision or value for {name}")
            model.load_state_dict(state, strict=True)
            eye = checkpoint.redraw.native.visual.camera(device=device)
        self.parameters = sum(t.numel() for t in model.parameters())
        if self.parameters != small_pen.PARAMETERS:
            raise ValueError("Unexpected parameter count")
        self.writer = checkpoint.redraw.native.Writer(eye, model.eval().requires_grad_(False).to(device))


class Model(Continuation):
    """The same visual inputs, writer, visible drafts and lessons at either width.

    Loading checks a user-supplied digest. The architecture alone does not tell
    us whether a model used a teacher. The optional projection is needed by a
    continuous writer and can be omitted for purely visual categorical writers.
    """

    @classmethod
    def load(cls, weights, sha256, *, device="cpu", projection=None, layer=None, pages=None):
        path, kind = _layout(weights, sha256)
        family = _Compact if kind == "small" else checkpoint.CheckpointPen
        pen = family(path, sha256, device=device, projection=projection)
        return cls(pen, device=device, layer=layer, pages=pages)

    def __call__(self, *parts, source=None, **options):
        """Join one or more typed, pictured or tokenized pieces before writing."""
        return self.write(self.prepare(*parts), source, **options)

    def resume(self, draft, **options):
        """Recompute history from pixels and grouping, then write only the suffix."""
        if isinstance(draft, bytes):
            draft = Draft.load(draft)
        if not isinstance(draft, Draft):
            raise TypeError("Supply a visual Draft or its PNG bytes")
        return draft.resume(self, **options)

    @staticmethod
    def lesson(draft, *, start=0):
        """Train the visible suffix after 'start' events and a real stop.

        Only use complete intended replies. A copied target must occur on
        this exact page. An arbitrary edit may still be held as a prefix.
        """
        from .lessons import Lesson

        if isinstance(draft, bytes):
            draft = Draft.load(draft)
        if not isinstance(draft, Draft):
            raise TypeError("Use a corrected Draft or its PNG bytes")
        page = checkpoint.redraw.native.Page.query(draft.question, passage=draft.source)
        return Lesson(page, draft.history, start)

    def workshop(self, *, resume=None, manifest_sha256=None, **options):
        """Fork an editable model. The original writer remains unchanged."""
        from .tune import Workshop

        if resume is None and manifest_sha256 is None:
            return Workshop(self, **options)
        if not resume or not manifest_sha256 or options:
            raise ValueError("Supply the previous course and manifest digest without changing options")
        return Workshop.resume(self, resume, manifest_sha256)

    def inventory(self):
        """Count the visual writer and camera. Optional post-processing is separate."""
        p = self.writer
        net = p.writer.model
        return dict(
            checkpoint=p.digest,
            layout=p.mode,
            width=net.cfg.width,
            writer=p.parameters,
            camera=sum(x.numel() for x in p.writer.camera.parameters()),
            projection_supplied=p.reader is not None,
            projection_in_feedback=p.mode == "address",
        )


def _inputs(pipe, args):
    if args.draft is not None:
        if args.history or args.question or args.source:
            raise ValueError("A draft already contains the question, source and history")
        with args.draft.open("rb") as f:
            page = Draft.load(f.read(MAX_BYTES + 1))
        q, p, prior = page.question, page.source, page.history
    else:
        if not args.question:
            raise ValueError("Supply a question or one saved draft")
        if not args.history and (args.through is not None or args.edit or args.edit_mark):
            raise ValueError("Editing requires --draft or --history")
        q = compose(pipe, args.question, None)
        p = compose(pipe, args.source, None)
        prior = History.load(args.history) if args.history else History()
    if args.through is not None:
        prior = prior.through(args.through)
    used = set()
    for name, items in (("text", args.edit), ("mark", args.edit_mark)):
        for raw in items:
            pos, equal, value = raw.partition("=")
            if (
                not equal
                or not pos.isdecimal()
                or not value
                or (name == "text" and len(value) != 1)
                or int(pos) in used
            ):
                raise ValueError("Give one change per visible glyph as index=value")
            replacement = pipe.prepare(decode(name, value)).working.visual
            if len(replacement) != 1:
                raise ValueError("Supply one replacement glyph")
            prior = prior.replace(int(pos), replacement.cells[0])
            used.add(int(pos))
    return q, p, prior


def write(pipe, args):
    from .vision import save

    dest = args.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    q, source, prior = _inputs(pipe, args)
    flags = dict(pictures_only=args.pictures_only, cache=not args.uncached)
    result = pipe.write(q, source, history=prior, maximum=args.maximum, **flags)
    # Keep the full answer for pages that exceed the smaller portable profile.
    try:
        png = Draft.from_response(result, previous=prior).png()
    except ValueError as exc:
        png = None
        transfer = dict(available=False, reason=str(exc))
    else:
        transfer = dict(available=True, file="draft.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as work:
        folder = Path(work) / "output"
        report = writer.publish(folder, pipe, result, prior, **flags)
        files = {name: (folder / name).read_bytes() for name in report["files"]}
        if png is not None:
            files["draft.png"] = png
            report["files"]["draft.png"] = digest(png).hexdigest()
        report.update(model=pipe.inventory(), draft=transfer)
        save(dest, report, files)
    return report


def run(argv):
    teach = argv[:1] == ["teach"]
    if teach:
        from . import teach as course

        p = course.parser()
        p.prog = "python -m equisymbol.model teach"
        argv = argv[1:]
    else:
        p = writer.parser()
        p.prog = "python -m equisymbol.model"
        p.add_argument(
            "--draft", type=Path, help="one saved visual draft PNG including the original inputs"
        )
    p.description = __doc__
    args = p.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(1)
    pipe = Model.load(
        args.weights, args.sha256, device=args.device, projection=getattr(args, "projection", None)
    )
    if teach:
        keys = ("scope", "rate", "horizon", "forecast", "seed")
        state = pipe.workshop(
            resume=args.resume,
            manifest_sha256=args.manifest_sha256,
            **{key: getattr(args, key) for key in keys if getattr(args, key) is not None},
        )
        return course.train(state, pipe, args.data, args.epochs, args.batch, args.output)
    return write(pipe, args)


def main(argv=None):
    try:
        report = run(list(sys.argv[1:] if argv is None else argv))
    except (OSError, ValueError, TypeError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
