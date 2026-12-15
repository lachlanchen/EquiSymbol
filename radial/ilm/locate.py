"""Return two visual intervals or abstentions for a pictured query on a full page.

Supply a typed key, token IDs, or measured pictures. Use --source-image
for an unmarked page. Returned PNG frames can be used as --question-frame.
The first trained relation is the heading and date in Word Origins.
"""

from __future__ import annotations
import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import torch
from ..glyph_input import Part
from ..stream_folio import Folio
from ..stream_ink_sheet import unpack
from .address import Reader
from .records import Media


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("question", "source"):
        for suffix in (
            "",
            "-tokens",
            "-bytes",
            "-qwen",
            "-image",
            "-glyph",
            "-frame",
            "-file",
            "-stream",
        ):
            p.add_argument(
                "--" + name + suffix, action=Part, dest=name, metavar="PATH" if suffix else "TEXT"
            )
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    return p


def execute(opts):
    start = perf_counter()
    torch.set_num_threads(1)
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise ValueError("Use a new output directory")
    net = Reader.load(opts.weights, opts.sha256)
    loaded = perf_counter()
    q = Media(net.keys).command(opts.question)
    f = net.page(Media(net.layer).command(opts.source))
    ready = perf_counter()
    result = f.ask(q)
    stop = perf_counter()
    doc = dict(
        schema=1,
        weights=opts.sha256,
        source=result.source,
        request=result.request,
        field_length=len(f.tape),
        key_length=len(q),
        present=result.present,
        seconds=dict(load=loaded - start, measure=ready - loaded, select=stop - ready),
    )
    files = {}
    for role in ("first", "second"):
        choice = getattr(result, role)
        if not choice.verify(f.tape):
            raise ArithmeticError("Unverifiable lift")
        info = doc[role] = dict(
            position=choice.position,
            probability=choice.probability,
            absence_probability=choice.absent_probability,
            abstained=choice.position is None,
        )
        answer = choice.answer
        if answer is None:
            continue
        plain = answer.sheet()
        framed = answer.png()
        if unpack(plain) != answer.visual or Folio.read(framed) != answer.visual:
            raise ArithmeticError("Changed answer on export")
        info.update(
            origin=answer.origin,
            visual=answer.visual.fingerprint,
            projection=answer.projection.text,
            missing=answer.projection.holes,
        )
        files[role + ".html"] = plain
        files[role + ".png"] = framed
        files[role + ".bin"] = answer.copy.packet
    doc["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    payload = json.dumps(doc, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        for k, v in files.items():
            (root / k).write_bytes(v)
        (root / "reply.json").write_text(payload, encoding="utf8")
        root.rename(dest)
    return doc


def main():
    p = parser()
    opts = p.parse_args()
    try:
        out = execute(opts)
    except (OSError, ValueError, RuntimeError) as e:
        p.error(str(e))
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
