"""Read a pictured, typed or edited page and return the chosen marks."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import torch

from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import png
from . import quote_or_silence as s
from .visible_reply import Carrier
from .visual_dialogue.ink import compose


def argument(parser, prefix, label):
    values = parser.add_mutually_exclusive_group(required=True)
    for name, help_ in (
        ("text", "literal text"),
        ("image", "uncropped PNG or JPEG"),
        ("glyphs", "one EquiSymbol .eqg packet"),
        ("tokens", "native token IDs as a JSON list"),
    ):
        values.add_argument(
            "--" + prefix + name, metavar=label, help=label.lower() + " as " + help_
        )


def value(args, prefix):
    key = prefix.replace("-", "_")
    if (text := getattr(args, key + "text")) is not None:
        return text
    if (values := getattr(args, key + "tokens")) is not None:
        return Pieces.native(json.loads(values))
    if (file := getattr(args, key + "glyphs")) is not None:
        return Carrier.receive(lexicon(), Path(file).read_bytes()).ink
    return Path(getattr(args, key + "image")).read_bytes()


def deposit(graphs):
    files, streams = {}, {}
    for name, tape in graphs.items():
        code = Carrier.make(lexicon(), tape)
        files[name + ".eqg"] = code.payload
        files[name + ".png"] = png(compose(code.ink))
        streams[name] = dict(
            size=len(tape),
            marks=tape.strip_labels().fingerprint,
            unidentified=len(code.unidentified),
            ids=code.addresses if not code.unidentified else None,
        )
    return streams, files


def prepare(reply, verdict=None):
    """Return the exact original address, even when the spelling has holes."""
    selection = reply.field.stream(0, len(reply.field), proposed=True)
    original = reply.field.stream(0, len(reply.field))
    assert original.cells[reply.left : reply.right] == reply.evidence.cells
    assert selection.cells[reply.left : reply.right] == reply.visual.cells
    name = reply.spelling()
    accepted = verdict is None or verdict.accepted
    status = "proposed" if verdict is None else ("released" if accepted else "withheld")
    ink = dict(page=original, working=selection)
    if accepted:
        ink.update(answer=reply.evidence, spelling=reply.visual)
    streams, files = deposit(ink)
    summary = dict(
        status=status,
        text=name.text if accepted else None,
        unreadable=list(name.holes) if accepted else None,
        interval=[reply.left, reply.right] if accepted else None,
        boxes=reply.boxes if accepted else None,
        mass=reply.probability,
        score=None if verdict is None else verdict.score,
        cutoff=None if verdict is None else verdict.cutoff,
        streams=streams,
        files={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    return summary, files


@torch.inference_mode()
def read(model, question, page):
    if isinstance(model, s.Reader):
        x = model.read(question, page)
        return prepare(x.proposal, x)
    return prepare(model.read(question, page))


def save(out, data, files):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    for k, v in files.items():
        (out / k).write_bytes(v)
    (out / "result.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    argument(parser, "", "PAGE")
    argument(parser, "question-", "QUESTION")
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory for the visual reply"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--check", type=Path, help="optional decision branch, supply calibration.json"
    )
    parser.add_argument("--sha256", help="independent digest of the calibration file")
    a = parser.parse_args(argv)
    if bool(a.check) != bool(a.sha256):
        parser.error("Supply both --check and --sha256 to withhold unsupported answers")
    if a.out.exists():
        raise FileExistsError("Choose an unused directory")
    torch.set_num_threads(1)
    t = perf_counter()
    if a.check:
        model = s.Reader.load(
            a.check, a.sha256, device=a.device, capture=a.device == "cuda"
        )
    else:
        model = s.System.load(
            s.DEEP, s.READER, device=a.device, capture=a.device == "cuda"
        )
    restore = perf_counter() - t
    page = value(a, "")
    question = value(a, "question-")
    start = perf_counter()
    data, files = read(model, question, page)
    data.update(
        seconds=perf_counter() - start,
        restore_s=restore,
        base=s.READER,
        decision=a.sha256,
        device=a.device,
    )
    save(a.out, data, files)
    print(
        json.dumps(
            {k: data[k] for k in ("status", "text", "interval", "score", "cutoff")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
