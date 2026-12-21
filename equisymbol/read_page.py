"""Open one page, ask independent questions and save editable glyph answers.

For example, pass --page flyer.png --text "Where?" --text "When?" --out my-run.
Use --visual for a fully pictured prompt, including typed questions.
"""

from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import argparse
import json
from tempfile import TemporaryDirectory

from . import sightline_model as app
from .reading import file_input
from .visual_dialogue import banded_page, exchange, ink, open_sheet, reading


class Question(argparse.Action):
    def __call__(self, parser, ns, value, option_string=None):
        if ns.questions is None:
            ns.questions = []
        ns.questions.append((option_string, value))


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    topic = p.add_mutually_exclusive_group(required=True)
    topic.add_argument(
        "--page",
        type=Path,
        help="Photo, glyph stream or previously exported page directory",
    )
    topic.add_argument("--passage", help="Render this text as the shared page")
    for flag in ("--text", "--image", "--glyphs", "--tokens"):
        p.add_argument(
            flag,
            dest="questions",
            metavar="QUESTION",
            action=Question,
            help="Repeat for another independent question",
        )
    p.add_argument("--out", type=Path, required=True)
    channel = p.add_mutually_exclusive_group()
    channel.add_argument(
        "--visual", action="store_true", help="Always use a visual question"
    )
    channel.add_argument(
        "--long",
        action="store_true",
        help="Use the usual answer instruction for each question",
    )
    display = p.add_mutually_exclusive_group()
    display.add_argument("--view", choices=tuple(open_sheet.foveal.UNIFORM))
    display.add_argument(
        "--retain",
        choices=("response", "mass", "contrast", "grid", "small"),
        help="Experimental page compression with a 768-site budget",
    )
    p.add_argument(
        "--limit", type=int, choices=None, help="1–512 decisions in visual or long mode"
    )
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--folder", type=Path)
    p.add_argument(
        "--model", choices=("original", *app.ADAPTATIONS), default="original"
    )
    a = p.parse_args(argv)
    if a.view is None and a.retain is None:
        a.view = "full2560"
    if a.retain is not None and a.model != "original":
        p.error("Use the original language weights with the measured page estimator")
    if not a.questions or a.out.exists():
        p.error("Ask at least one question and choose a new output folder")
    if a.limit is not None and (not (a.visual or a.long) or not 1 <= a.limit <= 512):
        p.error("--limit takes 1–512 in --visual or --long mode")
    return a


def source(path):
    path = Path(path)
    if path.is_dir():
        if (path / "material").is_dir() and (path / "reply.json").is_file():
            doc = json.loads(exchange.raw(path / "reply.json", 1 << 20))
            if doc.get("version") != "shared-page/1":
                raise ValueError("Use the directory for one shared page")
            item = material(path / "material")
            actual = {
                "material/" + k: sha256(data).hexdigest()
                for k, data in item.assets().items()
            }
            if doc.get("files") != actual or doc.get("rgb") != ink.visual_hash(
                item.picture()
            ):
                raise ValueError(
                    "The stored page changed. Open edited material separately"
                )
            return item
        return material(path)
    if path.suffix.lower() == ".eqg":
        return reading.opaque(exchange.raw(path, 48 << 20))
    return exchange.raw(path, 64 << 20)


def material(path):
    if not (path / banded_page.INDEX).is_file():
        return reading.folder(path)
    index = exchange.raw(path / banded_page.INDEX, 512)
    count = json.loads(index)["count"]
    if type(count) is not int or not 1 <= count <= banded_page.PARTS:  # noqa: E721
        raise ValueError("Invalid number of physical bands")
    bodies = {banded_page.INDEX: index}
    for i in range(count):
        for name in reading.PAGE:
            target = f"band-{i:02d}/{name}"
            bodies[target] = exchange.raw(path / target, 48 << 20)
    return banded_page.restore(bodies)


def remember(source_object, path):
    """Archive the answer-independent source once, without the attention tensors."""
    info = source_object.inspect()
    meta = dict(
        version="shared-page/1",
        source=info,
        rgb=ink.visual_hash(source_object.picture()),
    )
    bodies = {"material/" + k: v for k, v in source_object.assets().items()}
    meta["files"] = {k: sha256(v).hexdigest() for k, v in bodies.items()}
    exchange.save(path, meta, bodies)
    return meta


def answer(folder, product, mode, identity):
    """Separate reference to the shared page so many answers cost one source copy."""
    thin = replace(product, turn=replace(product.turn, page=None))
    record, assets = thin.export()
    record.update(version="page-answer/1", source_rgb=identity, channel=mode)
    record["inputs"]["page"] = dict(shared="../source", rgb=identity)
    if reading.opaque(assets["answer.eqg"]) != product.answer.displayed.ink:
        raise ValueError("Cannot read the emitted glyphs")
    exchange.save(folder, record, assets)
    return dict(
        folder=folder.name,
        text=record["text"],
        channel=mode,
        stop=record["stop"],
        complete=record["complete"],
        marks=record["files"]["answer.eqg"],
        record=sha256((folder / "reply.json").read_bytes()).hexdigest(),
    )


def open_material(reader, page, args):
    """Use a smaller state only when explicitly requested."""
    if args.retain is None:
        return open_sheet.open_page(reader, page, mode=args.view), None
    from .visual_dialogue import retained_sheet, site_estimator

    network = None
    pin = None
    if args.retain in ("mass", "response"):
        root = Path(__file__).resolve().parents[1]
        manifest = root / "evidence/stream-v1/retained-sheet/fit.json"
        weights = root / "models/glyph-stream/retained-sheet/estimator.safetensors"
        if not manifest.is_file() or not weights.is_file():
            raise FileNotFoundError(
                "This option needs the page estimator and its fit.json"
            )
        record = json.loads(exchange.raw(manifest, 1 << 20))
        if record["stage"] != "fit" or record["steps"] != 1152:
            raise ValueError("Incomplete page estimator")
        pin = record["weights"]
        network = site_estimator.load(weights, pin, reader.net.device)
    return retained_sheet.open_page(
        reader, page, mode=args.retain, estimator=network
    ), pin


def kept_grid(root, sheet, pin):
    """Save actual addresses and the binary mask, with one pixel per site."""
    from radial.stream_folio import png
    from PIL import Image

    plan = sheet.plan
    h, w = plan.shape
    plane = bytearray(h * w)
    for i in plan.keep:
        plane[i] = 255
    packet = png(Image.frombytes("L", (w, h), bytes(plane)))
    blob = (json.dumps(plan.record(), sort_keys=True, allow_nan=False) + "\n").encode()
    (root / "sites.png").write_bytes(packet)
    (root / "sites.json").write_bytes(blob)
    return dict(
        kept=len(plan.keep),
        sites=h * w,
        weights=pin,
        files={
            "sites.json": sha256(blob).hexdigest(),
            "sites.png": sha256(packet).hexdigest(),
        },
    )


def run(owner, args):
    if args.out.exists():
        raise FileExistsError(args.out)
    reader = banded_page.extend(owner)
    page = reader.inspect(source(args.page) if args.page else args.passage)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as stage:
        root = Path(stage) / "work"
        meta = remember(page, root / "source")
        repeated = []
        opening, pin = open_material(reader, page, args)
        with opening as sheet:
            for i, (kind, obj) in enumerate(args.questions, 1):
                material = source(obj) if kind == "--image" else file_input(kind, obj)
                request = reader.inspect(material)
                short = (
                    not (args.visual or args.long)
                    and request.lexical(reader.proc.tokenizer) is not None
                )
                result = sheet.ask(
                    request, document=short, sight=args.visual, limit=args.limit
                )
                mode = (
                    "short" if short else ("long" if result.turn.lexical else "visual")
                )
                repeated.append(answer(root / f"{i:04}", result, mode, meta["rgb"]))
                del result, request, material
            report = dict(
                version="open-sheet/1",
                model=reader.about,
                storage=asdict(sheet.storage),
                view=args.retain or args.view,
                source=meta,
                questions=repeated,
            )
            if args.retain:
                report["retention"] = kept_grid(root, sheet, pin)
        (root / "answers.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if args.out.exists():
            raise FileExistsError(args.out)
        root.rename(args.out)
    return report


def main(argv=None):
    args = arguments(argv)
    with app.opened(args.device, args.folder, arm=args.model) as reader:
        report = run(reader, args)
        for item in report["questions"]:
            print(json.dumps(item, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
