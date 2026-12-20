"""A question and answer travel as pictures. Plain text is an optional reading."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from radial.ilm.tokens import lexicon, Pieces
from radial.stream_folio import Glyph, png
from equisymbol.visible_reply import Carrier
from . import ink, layout, session


def pieces(data):
    if not isinstance(data, dict) or set(data) != {"vocabulary", "ids"}:
        raise ValueError("Supply vocabulary and ids")
    mode = data["vocabulary"]
    if mode not in ("native", "qwen"):
        raise ValueError("Use native or qwen token IDs")
    return (Pieces.native if mode == "native" else Pieces.partner)(data["ids"])


def raw(path, size):
    f = Path(path)
    if not f.is_file() or not 0 < f.stat().st_size <= size:
        raise ValueError("Use a smaller input file")
    return f.read_bytes()


def read(kind, value):
    if kind == "image":
        return raw(value, 32 << 20)
    if kind == "glyphs":
        return Carrier.receive(lexicon(), raw(value, 24 << 20))
    if kind == "layout":
        folder = Path(value)
        return layout.Page.unpack(
            {
                k: raw(folder / k, n << 20)
                for k, n in (
                    ("words.eqg", 24),
                    ("paper.png", 32),
                    ("positions.json", 2),
                )
            }
        )
    if kind == "tokens":
        return pieces(json.loads(raw(value, 128 << 10)))
    if kind == "text":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected nonempty text")
        return value
    raise ValueError("Unknown input")


def preview(marks):
    if not len(marks):
        return png(Image.new("RGB", (1, 1), "white"))
    return png(ink.compose(marks))


def view(assets, name, source):
    if source is None:
        return None
    if not isinstance(source, session.View):
        if not isinstance(source, str):
            raise TypeError("Expected a printed request")
        return dict(typed=source)
    assets[f"{name}/image.png"] = png(source.picture)
    m = dict(image=source.hash, positions=source.plane.length)
    if source.positions is not None:
        m["detected"] = len(source.positions.words)
        for k, v in source.positions.pack().items():
            assets[f"{name}/{k}"] = v
    if source.supplied is not None:
        assets[f"{name}/input.eqg"] = Carrier.make(lexicon(), source.supplied).payload
        m["supplied"] = len(source.supplied)
    return m


def export(model, opened, output, *, quote=None):
    assets = {}
    page = view(assets, "page", opened.source)
    question = view(assets, "question", output.request)
    answer = output.answer
    before = Carrier.make(lexicon(), answer.raw)
    assets["marks.eqg"] = before.payload
    assets["marks.png"] = preview(before.ink)
    assets["answer.eqg"] = answer.displayed.payload
    assets["answer.png"] = preview(answer.displayed.ink)
    manifest = dict(
        version="visual-dialogue/1",
        model=model.about,
        page=page,
        question=question,
        prompt_positions=output.prompt_positions,
        reused=output.reused,
        follow=output.follow,
        edited=output.edited,
        answer=answer.record(),
    )
    if quote:
        choice, words, packet = quote
        assets["quotation.eqg"] = packet.payload
        assets["quotation.png"] = preview(words.original)
        manifest["quotation"] = dict(
            boxes=words.boxes,
            reading=words.text() if words.boxes else None,
            marks=words.original.fingerprint,
            log_probability=choice.log_mass if choice else None,
        )
    manifest["files"] = {k: sha256(v).hexdigest() for k, v in assets.items()}
    return manifest, assets


def save(folder, manifest, assets):
    path = Path(folder)
    if path.exists():
        raise FileExistsError("Choose a fresh output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        work = Path(tmp) / "presentation"
        for k, v in assets.items():
            f = work / k
            if (
                f.is_absolute() != work.is_absolute()
                or ".." in Path(k).parts
                or Path(k).is_absolute()
            ):
                raise ValueError("Expected a relative file name")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(v)
            if sha256(f.read_bytes()).hexdigest() != manifest["files"][k]:
                raise ValueError("Incomplete output")
        (work / "reply.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        work.rename(path)


def edit(value):
    if "=" not in value:
        raise ValueError(
            "Use a zero-based index followed by = and an image or a minus sign"
        )
    number, src = value.split("=", 1)
    if not number.isdecimal():
        raise ValueError("Use a word index")
    return int(number), None if src == "-" else Glyph.from_image(
        ink.photo(raw(src, 32 << 20))
    )
