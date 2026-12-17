"""Open a whole page once, then ask questions, make a visual edit, fill gaps or write.

The atlas is for display. A numbered frame is the original-resolution stream.
Only a complete, unambiguous spelling can become a native token stream.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from radial import stream_symbols as codes
from radial.ilm.language import Lens
from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import Folio
from . import stream
from .field_system import OneField, Sheet
from .scan_plane import UNKNOWN
from .vision import save


class Pages:
    """Lossless pictures and optional symbol transport for one response."""

    def __init__(self):
        self.files = {}

    def add(self, key, image):
        if not isinstance(image, Folio):
            raise TypeError("Expected a visual stream")
        if not len(image):
            return dict(count=0, frames=[], fingerprint=image.fingerprint, preview=None)
        image = image.strip_labels()
        names = []
        cursor = 0
        for j, png in enumerate(image.pages(limit=256)):
            name = f"{key}-{j:04}.png"
            if name in self.files:
                raise ValueError("Repeated stream name")
            # Decode pixels alone before making the stream available for reuse.
            current = Folio.read(png)
            if current.cells != image.cells[cursor : cursor + len(current)]:
                raise ValueError("Frame changes the proposed shapes")
            self.files[name] = png
            names.append(name)
            cursor += len(current)
        assert cursor == len(image)
        preview = key + "-preview.png"
        from radial.stream_folio import png as encode

        self.files[preview] = encode(image.canvas(columns=min(len(image), 16)))
        return dict(count=len(image), frames=names, fingerprint=image.fingerprint, preview=preview)

    def tokens(self, key, lens, equisymbol):
        answer = dict(letters=lens.cells, holes=lens.holes, text=lens.text, tokens=None)
        if lens.text is None or not lens.text:
            return answer
        ids = tuple(lens.tokens())
        answer["tokens"] = ids
        if equisymbol:
            packed = codes.encode(ids)
            if codes.decode(packed).ids != ids:
                raise ArithmeticError("Symbol round trip failed")
            self.files[key + ".walsh"] = packed
            answer.update(field=key + ".walsh", alphabet=codes.CODE)
        return answer

    def commit(self, root, report):
        report["files"] = {k: sha256(v).hexdigest() for k, v in self.files.items()}
        save(root, report, self.files)


def view(value):
    kind, source = value
    if kind == "image":
        p = Path(source)
        if not 0 < p.stat().st_size <= 64 << 20:
            raise ValueError("Expected an encoded page up to 64 MiB")
        return p.read_bytes()
    if kind == "frames":
        names = json.loads(source)
        if (
            not isinstance(names, list)
            or not 0 < len(names) <= 1024
            or not all(isinstance(k, str) for k in names)
        ):
            raise ValueError("Supply a JSON list of numbered frames")
        files = [Path(k) for k in names]
        if sum(p.stat().st_size for p in files) > 128 << 20:
            raise ValueError("Use a smaller set of frames")
        return Folio.join(p.read_bytes() for p in files)
    if kind == "walsh":
        path = Path(source)
        if not 0 < path.stat().st_size <= codes.CAP * codes.BYTES:
            raise ValueError("Malformed symbol packet")
        return Pieces.native(list(codes.decode(path.read_bytes()).ids))
    return stream.decode(kind, source)


def spelling(response):
    """A missing spelling is always a hole, including an edited or unnamed scan glyph."""
    marks = response["visual"]
    holes = set(response.get("unknown", ()))
    if response.get("text") is not None:
        result = Lens(
            tuple(None if j in holes or s == UNKNOWN else s for j, s in enumerate(response["text"]))
        )
    else:
        model = lexicon()
        result = Lens(tuple(None if j in holes else model.known(g) for j, g in enumerate(marks.cells)))
    if len(result.cells) != len(marks):
        raise ValueError("Spelling and glyph counts differ")
    return result


def edit(page, changes):
    changed = {}
    for value in changes:
        left, sep, raw = value.partition("=")
        if not sep or not left.isdecimal():
            raise ValueError("Use a zero-based address followed by = and a glyph")
        index = int(left)
        if index in changed or not 0 <= index < len(page):
            raise ValueError("Each edit needs a distinct position on the page")
        if raw.startswith("@"):
            g = stream.decode("mark", raw[1:])
        else:
            part = page.model.language.prepare(raw).working.visual
            if len(part) != 1:
                raise ValueError("Enter one mark or @image-file")
            g = part.cells[0]
        page = page.replace(index, g)
        changed[index] = g.digest
    return page, changed


def parts(page, archive):
    """Allow streams longer than one regular paragraph."""
    records = []
    for a in range(0, len(page), 256):
        end = min(a + 256, len(page))
        actual = page.slice(a, end, original=True)
        proposed = page.slice(a, end)
        if isinstance(page.native, Sheet):
            boxes = page.native.slice(a, end)["locations"]
        else:
            boxes = page.native.field.region(a, end)
        record = archive.add(f"source-{a}", actual)
        working = record if proposed.cells == actual.cells else archive.add(f"field-{a}", proposed)
        records.append(dict(start=a, end=end, observed=record, working=working, boxes=boxes))
    return records


def prompt(model, x):
    q = view(x)
    # Questions supplied as photos enter via the same learned camera gate.
    if x[0] == "image":
        page = model.open(q)
        if not len(page) or len(page) > 960:
            raise ValueError("The question image has no signs or exceeds 960 cells")
        return page.slice(0, len(page))
    return q


def quote(out, archive, key, name, walsh):
    record = {
        k: out[k]
        for k in ("status", "stop", "start", "end", "locations", "probability", "word")
        if k in out
    }
    if out["status"] == "ok":
        record["source"] = archive.add(key + "-source", out["original"])
        record["answer"] = archive.add(key, out["visual"])
        if name:
            record["spelling"] = archive.tokens(key, spelling(out), walsh)
    return record


def generate(out, archive, key, name, walsh):
    result = dict(status=out.status)
    if out.reply is not None:
        result["stop"] = out.reply.stop
        result["answer"] = archive.add(key, out.visual)
        if name:
            result["spelling"] = archive.tokens(key, spelling({"visual": out.visual}), walsh)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=("read", "open", "fill", "write"))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    for slot in ("source", "question"):
        for kind, help_text in [
            ("", "typed text"),
            ("-image", "uncut picture file or an exported numbered frame"),
            ("-mark", "one image supplied as a single visual cell"),
            ("-frames", "JSON array of numbered frame filenames"),
            ("-ink", "saved ink HTML file"),
            ("-tokens", "JSON array of native content token IDs"),
            ("-walsh", "saved .walsh token signal"),
        ]:
            p.add_argument(
                "--" + slot + kind, dest=slot, action=stream.Append, help=help_text, metavar="INPUT"
            )
    p.add_argument(
        "--edit",
        action="append",
        default=[],
        metavar="N=GLYPH",
        help="replace one sign at N by a character or @file",
    )
    p.add_argument("--sites", nargs="+", type=int, help="zero-based sites to conceal for fill")
    p.add_argument(
        "--window",
        nargs=2,
        type=int,
        metavar=("FIRST", "END"),
        help="use positions [FIRST, END) for writing or filling",
    )
    p.add_argument("--maximum", type=int, help="maximum number of free choices when writing")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--pictures-only", action="store_true")
    group.add_argument(
        "--codes",
        action="store_true",
        help="include the balanced Walsh representation of any fully spelled reply",
    )
    return p


def validate(args):
    if len(args.source or []) != 1:
        raise ValueError("Provide one input page")
    n = len(args.question or [])
    if not (1 <= n <= 32 if args.action in ("read", "write") else n == 0):
        raise ValueError("Read and write take 1–32 questions. Open and fill take none.")
    if (args.action == "fill") != bool(args.sites):
        raise ValueError("Supply --sites only for fill")
    if args.window and args.action not in ("fill", "write"):
        raise ValueError("Reading always considers the supplied page")
    if args.maximum is not None and (args.action != "write" or not 1 <= args.maximum <= 128):
        raise ValueError("Use --maximum 1–128 only with write")
    if args.codes and args.action == "open":
        raise ValueError("Use --codes with a reply")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)


@torch.inference_mode()
def execute(args, model):
    archive = Pages()
    start = perf_counter()
    page = model.open(view(args.source[0]))
    if not len(page):
        raise ValueError("The model found no readable signs")
    page, changes = edit(page, args.edit)
    opened = perf_counter() - start
    result = dict(
        action=args.action,
        model=args.sha256,
        parameters=model.inventory()["parameters"],
        camera=page.camera,
        layout_logit=page.logit,
        open_seconds=opened,
        changes=changes,
        length=len(page),
        answers=[],
        page=parts(page, archive),
    )
    a, b = args.window or (0, len(page))
    if not 0 <= a < b <= len(page):
        raise ValueError("Window must be inside the source")
    speak = not args.pictures_only
    if args.action == "fill":
        sites = tuple(args.sites)
        if len(set(sites)) != len(sites) or any(i < a or i >= b for i in sites):
            raise ValueError("Fill distinct absolute positions in the supplied window")
        t = perf_counter()
        out = page.complete([i - a for i in sites], start=a, end=b, pictures_only=True)
        data = dict(
            seconds=perf_counter() - t,
            sites=sites,
            window=(a, b),
            answer=archive.add("drawn", out.visual),
            filled=archive.add("filled", out.filled),
        )
        if speak:
            data["spelling"] = archive.tokens("drawn", spelling({"visual": out.visual}), args.codes)
        result["answers"].append(data)
    for index, x in enumerate(args.question or ()):
        q = prompt(model, x)
        key = f"reply-{index:03}"
        t = perf_counter()
        if args.action == "read":
            out = page.ask(q)
            elapsed = perf_counter() - t
            item = quote(out, archive, key, speak, args.codes)
        else:
            out = page.write(q, start=a, end=b, maximum=args.maximum or 128, pictures_only=True)
            elapsed = perf_counter() - t
            item = generate(out, archive, key, speak, args.codes)
            item["window"] = (a, b)
        result["answers"].append(item | dict(seconds=elapsed))
    archive.commit(args.output, result)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    validate(args)
    torch.set_num_threads(1)
    model = OneField.load(args.manifest, args.sha256, device=args.device)
    out = execute(args, model)
    print(
        json.dumps(
            dict(
                result=str(args.output / "result.json"),
                length=out["length"],
                camera=out["camera"],
                answers=[v.get("spelling", {}).get("text") for v in out["answers"]],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
