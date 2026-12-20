"""Ask about a depicted subject using the book in docs/forms.html.

The question tool makes a picture. The desk and terminal read only what was
actually supplied. No title, answer, box, slot index or choice of era travels
from the question tool to the reader.
"""

from contextlib import contextmanager
from pathlib import Path
import argparse
import json

from PIL import Image

from radial.stream_folio import Folio, Glyph, png
from .visual_dialogue import ink, open_forms, volume

ROOT = volume.BASE
E = ROOT / "evidence/stream-v1/open-inscription"
BOOK = "be2f713ece4ee30f5c658329f46a92cca38a48164eada36742485404677d02ef"
LOCATOR = "452f8bfe4a4b8a1c7885c3be0cbf8b1c2cdc7d8b963f1a90309c90d643c30166"
EDITION = "b3288d846106ab929db6b1b770809a8fcc498d88fb98c659023d676244e929dd"
DESK = "bccffce58b2f4fe602f7598a6be4204983850b91dc02ef152e28d2fde57f358f"


def insert(question, image):
    if question.count("@") != 1:
        raise ValueError("Place one @ in the question for the subject")
    # A transparent picture is printed over paper, preserving aspect ratio.
    bg = Image.new("RGB", (28, 44), "white")
    g = image.convert("RGBA")
    g.thumbnail((25, 25), Image.Resampling.BICUBIC)
    bg.paste(
        g, ((bg.width - g.width) // 2, (bg.height - g.height) // 2), g.getchannel("A")
    )
    if min(bg.convert("L").getextrema()) >= 235:
        raise ValueError("The inserted picture is blank")
    cells = ink.typeset(question).cells
    slot = ink.CLUSTERS.findall(question).index("@")
    folio = Folio(cells[:slot] + (Glyph.from_image(bg),) + cells[slot + 1 :])
    return folio


def prepare(question, *, atlas=None, stage="oracle", picture=None, book=None):
    if (atlas is None) == (picture is None):
        raise ValueError("Use either a local image or a single atlas form")
    if atlas is not None:
        book = book or open_forms.Atlas()
        entry = book.lookup(atlas)
        r = (
            next((p for p in entry.pictures if p["stage"] == stage), None)
            if entry
            else None
        )
        if r is None:
            raise ValueError("That drawing is absent from this edition")
        picture = book.picture(r)
    stream = insert(question, ink.photo(picture))
    return png(ink.snapshot(stream))


def checked(path, pin):
    data = path.read_bytes()
    if pin and open_forms.digest(data) != pin:
        raise ValueError("Incorrect release for " + path.name)
    return json.loads(data)


def load(model, edition, score, experimental=False, *, mixed=False):
    from safetensors.torch import load_file
    from .visual_dialogue import (
        focus,
        subject,
        fovea,
        network,
        reference,
        runtime,
        inline_reading,
    )

    # No shelf database or private reference tiles.
    spec = checked(reference.RECEIPT, BOOK)
    if (
        spec["weights"] != edition.book_weights
        or runtime.sha(reference.WEIGHTS) != edition.book_weights
        or spec["gpu"]["base"]["sha256"] != model.about["base"]
        or spec["gpu"]["revision"] != model.about["revision"]
    ):
        raise ValueError("Different backbone or book update")

    def restore(net, record, path):
        net.load_state_dict(load_file(path), strict=True)
        if sum(p.numel() for p in net.parameters()) != record["parameters"]:
            raise ValueError("Missing weight tensors")
        return net.eval().requires_grad_(False).to(model.trunk.device)

    update = restore(network.Update(model.trunk), spec, reference.WEIGHTS)
    atlas = open_forms.Atlas()
    info = dict(
        source=model.about["source"],
        base=model.about["base"],
        revision=model.about["revision"],
        arm="adapted",
        weights=edition.book_weights,
        shelf=open_forms.FILES[str(open_forms.CATALOG)],
        publication=open_forms.FILES[str(open_forms.FILE)],
        device=str(model.trunk.device),
        extra_parameters=spec["parameters"],
    )
    if mixed:
        if score is not None:
            raise ValueError("The mixed demonstration uses the release in reader.json")
        writer, extra = inline_reading.restore(
            model, edition.mixed, reference.RECEIPT, edition.mixed_weights
        )
        info.update(
            inline=extra,
            extra_parameters=info["extra_parameters"] + extra["parameters"],
        )
        return reference.Reader(model, atlas, update, info, writer)
    fit = checked(focus.PUBLIC / "fit.json", LOCATOR)
    result = checked(E / "result.json", score)
    if result["base"] != BOOK or result["locator"] != LOCATOR:
        raise ValueError("Different illustrated index")
    if not (result["accepted"] or experimental):
        raise ValueError(
            "The illustrated index is experimental. Use --experimental to test it."
        )
    path = subject.ROOT / "point.safetensors"
    if runtime.sha(path) != fit["weights"]:
        raise ValueError("Different subject locator")
    point = restore(fovea.PointNet(), fit, path)
    alphabet = atlas.alphabet(illustrated=True)
    reader = reference.Reader(model, atlas, update, info)
    return focus.Focused(
        reader,
        subject.Locator(point, alphabet),
        dict(
            weights=fit["weights"],
            parameters=fit["parameters"],
            alphabet=len(alphabet.names),
            fit=LOCATOR,
            recommended=result["accepted"],
            edition="Wikimedia Commons and Unihan",
        ),
    )


@contextmanager
def open_atlas(device, score=None, *, experimental=False, mixed=False):
    from . import visual_reader as app

    checked(app.RECEIPT, EDITION)
    edition = app.Edition.checked()
    with app.open_reader(device, edition=edition) as (model, _):
        yield model, load(model, edition, score, experimental, mixed=mixed)


def serve(args):
    from .visual_dialogue import web

    with open_atlas(
        args.device, args.expected, experimental=args.experimental, mixed=args.mixed
    ) as (
        model,
        reader,
    ):
        with web.Studio(args.port, model, library=reader) as server:
            print(f"http://127.0.0.1:{server.server_port}/?lang=zh", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


def main():
    a = argparse.ArgumentParser(description=__doc__)
    subs = a.add_subparsers(dest="task", required=True)
    new = subs.add_parser("prepare")
    new.add_argument("question")
    opt = new.add_mutually_exclusive_group(required=True)
    opt.add_argument("--atlas")
    opt.add_argument("--picture", type=Path)
    new.add_argument("--stage", choices=("oracle", "bronze", "seal"), default="oracle")
    new.add_argument("--out", type=Path, required=True)
    ask = subs.add_parser("answer")
    ask.add_argument("question")
    ask.add_argument(
        "--kind",
        choices=("text", "glyphs", "image", "tokens", "layout"),
        default="text",
    )
    ask.add_argument("--out", type=Path, required=True)
    server = subs.add_parser("serve")
    server.add_argument("--port", type=int, default=8193)
    for ap in (server, ask):
        ap.add_argument("--device", choices=("0", "1", "cpu"), default="cpu")
        ap.add_argument("--expected", help="SHA-256 of the open-inscription result")
        ap.add_argument("--experimental", action="store_true")
        ap.add_argument(
            "--mixed",
            action="store_true",
            help="Enable Split with the original title generator",
        )
    args = a.parse_args()
    if args.task == "prepare":
        b = prepare(
            args.question,
            atlas=args.atlas,
            stage=args.stage,
            picture=args.picture.read_bytes() if args.picture else None,
        )
        with args.out.open("xb") as f:
            f.write(b)
        print(open_forms.digest(b))
    elif args.task == "serve":
        if not 1024 <= args.port <= 65535:
            a.error("Specify a user port")
        serve(args)
    else:
        from .visual_dialogue import exchange

        question = exchange.read(args.kind, args.question)
        with open_atlas(
            args.device, args.expected, experimental=args.experimental, mixed=args.mixed
        ) as (
            _,
            reader,
        ):
            item = reader.consult(question, mixed=args.mixed)
            record, assets = item.export(reader.about)
            exchange.save(args.out, record, assets)
            print(
                json.dumps(
                    dict(
                        status=item.status,
                        title=item.title.text,
                        stop=item.reply.stop if item.reply else None,
                        marks=record.get("answer", {}).get("marks", []),
                        original_crop=record.get("focus", {}).get("crop"),
                        seconds=item.elapsed["total_s"],
                    ),
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
