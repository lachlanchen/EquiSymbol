"""Return original pixels from one answer, without naming them before selection."""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import time

import torch
from radial.ilm.tokens import lexicon
from .visible_reply import Carrier
from .answer_ink import Reader, DEFAULT


def quote(model, carrier):
    if not len(carrier.ink):
        return dict(start=None, stop=None, mass=None), carrier
    choice = model.select(carrier.ink)
    rec = dict(start=choice.start, stop=choice.stop, mass=choice.mass)
    answer = Carrier.make(lexicon(), choice.glyphs)
    if carrier.ink.cells[choice.start : choice.stop] != answer.ink.cells:
        raise ValueError("Extraction changed the visible marks")
    return rec, answer


def main():
    p = argparse.ArgumentParser(
        description="Select a short answer from an EQG reply. The original is preserved."
    )
    p.add_argument("reply", type=Path, help="An answer.eqg from the reader")
    p.add_argument("--out", required=True, type=Path, help="New directory")
    p.add_argument("--model", type=Path, default=DEFAULT)
    opt = p.parse_args()
    torch.set_num_threads(1)
    source = Carrier.receive(lexicon(), opt.reply.read_bytes())
    layer = Reader.load(opt.model)
    start = time.perf_counter()
    chosen, ans = quote(layer, source)
    duration = time.perf_counter() - start
    chosen.update(
        source=source.ink.fingerprint,
        output=ans.ink.fingerprint,
        text="".join(ans.characters) if not ans.unidentified else None,
        seconds=duration,
    )
    opt.out.mkdir(parents=True, exist_ok=False)
    (opt.out / "answer.eqg").write_bytes(ans.payload)
    if len(ans.ink):
        ans.ink.canvas(columns=min(32, len(ans.ink))).save(opt.out / "answer.png")
    message = json.dumps(chosen, ensure_ascii=False, indent=2, allow_nan=False)
    (opt.out / "selection.json").write_text(message + chr(10))
    print(message)


if __name__ == "__main__":
    main()
