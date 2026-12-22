"""Read an open slot and return the selected glyphs in the observed typeface.

The two-typeface writer needs a signed service receipt and corresponding
weights. The original one-typeface reader remains available via write_phrase.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import cv2
import numpy as np
import torch
from . import write_phrase as single
from .visual_dialogue import paired_letters as pair


BASE = single.read_gap.BASE
HOME = BASE / "models" / "glyph-stream" / "paired-letters"
BOOK = BASE / "models" / "glyph-stream" / "writing-phrases" / "training" / "book.npz"
RECORD = BASE / "evidence" / "stream-v1" / "paired-letters" / "service.json"


class Reader(single.Reader):
    """Keep two incoming alphabets and a single matrix for missing phrases."""

    def __init__(self, model, palette, book):
        super().__init__(model, palette, book)
        pair.check(self.books)
        self.eyes = list(pair.combine(*self.eyes))
        assert self.eyes[0].phrases.data_ptr() == self.eyes[1].phrases.data_ptr()

    @classmethod
    def load(cls, directory=HOME, *, study=None, with_table=False):
        if study is None:
            if not RECORD.is_file():
                raise FileNotFoundError(
                    "This research checkpoint has no published receipt."
                )
            record = json.loads(RECORD.read_bytes())
            if not record["eligible"] and Path(directory) == HOME:
                raise ValueError(
                    "Experimental weights remain local. Use python -m equisymbol.write_phrase for the previous checkpoint."
                )
            study = record["model"]
        source = single.read_gap.verified(BOOK, study["book"])
        with np.load(source, allow_pickle=False) as bank:
            material = {
                k: bank[k]
                for k in bank.files
                if k.startswith(("alphabet", "pictures", "phrases"))
            }
        lens = single.g.Palette.open(
            single.read_gap.verified(single.read_gap.ROOT / "atlas.npz", study["atlas"])
        )
        state = single.read_state(Path(directory) / "writer.safetensors", with_table)
        if single.checksum(state) != study["complete" if with_table else "retained"]:
            raise ValueError("Different fit")
        model = single.p.Writer(len(material["phrases0"]), with_table=with_table)
        model.load_state_dict(state, strict=True)
        return cls(model, lens, material)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    modes = ("text", "tokens", "image", "glyphs")
    for mode in modes:
        group.add_argument("--" + mode)
    parser.add_argument("--slot", type=int, help="first position, starting at 1")
    parser.add_argument("--serif", action="store_true")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--choices", nargs="+")
    parser.add_argument("--model", type=Path, default=HOME)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.single and args.choices:
        parser.error("The choices require a four-mark gap.")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reader = Reader.load(args.model)
    route = next(v for v in modes if getattr(args, v) is not None)
    scan = reader.view(route, getattr(args, route), args.serif)
    if args.single:
        response = reader.predict(
            scan, single.locate(scan, 1) if args.slot is None else args.slot
        )
    else:
        bank = (
            [reader.view("text", v, scan.serif) for v in args.choices]
            if args.choices
            else None
        )
        response = reader.write(scan, args.slot, options=bank)
    info = single.read_gap.publish(args.out, scan, response)
    print(
        json.dumps(
            dict(answer=str(args.out / "answer.eqg"), gap=info["gap"]),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
