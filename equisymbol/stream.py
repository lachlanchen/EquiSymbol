"""A local command line for one visual stream. Fields may mix several kinds of input."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import torch

from radial.ilm.paper import photo
from radial.ilm.tokens import Pieces
from radial.stream_folio import Glyph
from radial.stream_ink_sheet import sheet, unpack
from .feedback import readback
from .library import Dictionary
from .pipeline import Pipeline
from .vision import VisualInput, save

INDEX_SHA = "8be5dc237eea94e1f040bf3145e1d69a87fc3899a59433844cd68e88d3a00854"


class Append(argparse.Action):
    """Accept repeatable arguments in the order in which they appear."""

    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest, None) or []
        kind = option_string.partition("--" + self.dest)[2].lstrip("-") or "text"
        setattr(namespace, self.dest, previous + [(kind, values)])


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("method", choices=("prepare", "read", "predict", "write", "consult"))
    for name in ("question", "source"):
        for kind, help_text in [
            ("", "typed text"),
            ("-image", "path to a page image, cut automatically"),
            ("-ink", "path to an earlier .html stream"),
            ("-mark", "a single image as one glyph"),
            ("-tokens", "JSON array of native token IDs"),
        ]:
            p.add_argument("--" + name + kind, dest=name, action=Append, help=help_text)
        p.add_argument(
            "--edit-" + name, action="append", metavar="N=GLYPH", help="replace at zero-based N"
        )
    p.add_argument("--feedback", type=Path, help="folder with the external feedback writer")
    p.add_argument(
        "--dictionary", type=Path, help="folder with the verified private training dictionary"
    )
    p.add_argument("--index", type=Path, help="optional pinned optical matrix")
    p.add_argument("--correction", choices=("full", "small", "none"), default="full")
    p.add_argument("--maximum", type=int, default=128)
    p.add_argument("--sites", help="comma-separated zero-based covered source indices")
    p.add_argument("--reveal", action="store_true", help="also encode the full page after prediction")
    p.add_argument("--pictures-only", action="store_true")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--output", required=True, type=Path, help="new output folder")
    return p


def decode(kind, value):
    if kind == "text":
        return value
    if kind == "tokens":
        return Pieces.native(json.loads(value))
    with Path(value).open("rb") as src:
        raw = src.read((24 << 20) + 1)
    if kind == "ink":
        return unpack(raw)
    if kind == "image":
        return photo(raw)
    if kind == "mark":
        return Glyph.from_image(photo(raw))
    raise ValueError("Unknown input kind")


def compose(pipe, parts, edits):
    if not parts:
        if edits:
            raise ValueError("Cannot edit an absent field")
        return None
    s = pipe.prepare(*(decode(k, v) for k, v in parts))
    for edit in edits or ():
        pos, sep, item = edit.partition("=")
        if not sep or len(item) != 1:
            raise ValueError("Use a zero-based address and one replacement glyph")
        s = s.replace(int(pos), pipe.prepare(item).working.cells[0])
    return s


def validate(args):
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    if not args.question or (args.method in ("read", "predict") and not args.source):
        raise ValueError("Supply the question and any required source")
    if args.method == "consult" and (not args.dictionary or args.source):
        raise ValueError("Use a dictionary and question alone for a visit")
    if args.dictionary and args.method != "consult":
        raise ValueError("Only consult uses a dictionary")
    if args.feedback and args.method not in ("write", "consult"):
        raise ValueError("Only write and consult use external feedback")
    if args.correction != "full" and (args.method != "consult" or not args.feedback):
        raise ValueError("The correction changes only the illustrated feedback writer")
    if args.method == "predict":
        if not args.sites:
            raise ValueError("Choose positions with --sites")
    elif args.sites or args.reveal:
        raise ValueError("Use --sites and --reveal for prediction only")
    if not 1 <= args.maximum <= 128:
        raise ValueError("Choose one to 128 actions")


def run(args):
    validate(args)
    if args.device == "cpu":
        torch.set_num_threads(1)
    index = (args.index, INDEX_SHA) if args.index else None
    layer = VisualInput(index=index, device=args.device)
    with ExitStack() as stack:
        pages = stack.enter_context(Dictionary(args.dictionary)) if args.dictionary else None
        pipe = Pipeline(
            layer=layer,
            pages=pages,
            writer=args.feedback,
            device=args.device,
            correction=None if args.correction == "none" else args.correction,
        )
        q = compose(pipe, args.question, args.edit_question)
        p = compose(pipe, args.source, args.edit_source)
        result = dict(
            method=args.method,
            pictures_only=args.pictures_only,
            page_sensor=layer.weights[1],
            index=index[1] if index else None,
        )
        files = {}

        def put(name, f):
            if len(f):
                data = sheet(f)
                if unpack(data) != f:
                    raise ValueError("A saved stream changed the ink")
                files[name + ".html"] = data
            return dict(length=len(f), visual=f.fingerprint)

        for key, s in (("question", q), ("source", p)):
            if s is None:
                continue
            info = result[key] = put(key, s.working.visual)
            info["observed"] = s.original.fingerprint
            if s.original.visual != s.working.visual:
                put(key + "-observed", s.original.visual)
            info["changes"] = [
                j
                for j, (g, h) in enumerate(zip(s.working.cells, s.original.cells, strict=True))
                if g != h
            ]
            info["boxes"] = [
                dict(start=r["start"], stop=r["stop"], boxes=r["boxes"], original=r["original"])
                for r in s.original.doc.index
                if "boxes" in r
            ]
        options = dict(maximum=args.maximum, pictures_only=args.pictures_only)
        reply = None
        if args.method == "predict":
            from safetensors.torch import save as pack

            sites = [int(x) for x in args.sites.split(",")]
            cross = pipe.inspect(q, p, sites, reveal=args.reveal)
            features = dict(prediction=cross.prediction.values, erased=cross.erased.values)
            if cross.reference is not None:
                features["diagnostic"] = cross.reference.values
            files["states.safetensors"] = pack(
                {k: v.detach().cpu().contiguous() for k, v in features.items()}
            )
            result["prediction"] = dict(
                sites=sites,
                windows=cross.windows,
                coverage=cross.coverage,
                shape=list(features["prediction"].shape),
                fields=sorted(features),
            )
        elif args.method == "read":
            reply = pipe.read(q, p)
        elif args.method == "write":
            reply = pipe.write(q, p, **options)
        elif args.method == "consult":
            reply = pipe.consult(q, **options)
            ref = reply.visit.query.visit.reference
            result["title"] = dict(
                put("title", reply.visit.subject),
                left=ref.address.left,
                right=ref.address.right,
                address=ref.copy.packet.hex(),
                probability=ref.probability,
                second=ref.second,
            )
            if reply.source:
                result["page"] = dict(length=len(reply.source), visual=reply.source.original.fingerprint)
        if reply is not None:
            result["status"] = reply.status
            if reply.reply is not None:
                a = reply.reply
                answer = result["answer"] = dict(
                    put("answer", reply.visual),
                    stop=a.stop,
                    evidence=reply.evidence.fingerprint,
                    origins=[
                        dict(c.record(), location=reply.locate(i)) for i, c in enumerate(reply.citations)
                    ],
                )
                if reply.evidence != reply.visual:
                    put("evidence", reply.evidence)
                if a.copy is not None:
                    answer["address"] = a.copy.packet.hex()
                if isinstance(a.trace, dict) and "boundaries" in a.trace:
                    files["events.json"] = (json.dumps(a.trace["boundaries"]) + "\n").encode()
                if not args.pictures_only:
                    labels = reply.spelling()
                    answer["projection"] = dict(
                        cells=labels.cells, holes=labels.holes, ids=labels.tokens()
                    )
                    if args.feedback:
                        answer["interpretation"] = readback(a, minimum=0)
        if args.method in ("consult", "write"):
            result["pen"] = (
                "feedback" if args.feedback else "lookup-only" if args.method == "consult" else "bundled"
            )
            if args.method == "consult" and args.feedback:
                result["correction"] = args.correction
        result["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
        save(args.output, result, files)
        return result


def main(argv=None):
    p = parser()
    try:
        r = run(p.parse_args(argv))
    except (OSError, ValueError, TypeError) as e:
        p.error(str(e))
    print(json.dumps(r, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
