"""Compile just the spelling choices of the fixed projector on categorical pen drawings."""

from pathlib import Path
from collections import Counter
import struct
from time import perf_counter

from safetensors.torch import load_file
import torch

from equisymbol import lessons
from radial import stream_scalar as scalar
from radial.ilm import redraw
from research.glyph_law import inputs as data
from research.stream_legend import sha, write

PROTOCOL = "8defb1bde912b800999085b4308c544d4be0215a5a74b1e86b75242322be37cc"
PUBLIC = data.PUBLIC / "spell"
DIRECTORY = Path("models/glyph-stream/spell")
TABLE = DIRECTORY / "readings.bin"
RECEIPT = PUBLIC / "compiled.json"
PROJECT = redraw.FOLDER / "projection.safetensors"
FORMAT = struct.Struct("<HII")


def projection():
    if sha(PROJECT) != redraw.PAPER:
        raise ValueError("Wrong original projector")
    model = redraw.native.visual.Names()
    model.load_state_dict(
        {
            k.removeprefix("names."): v
            for k, v in load_file(str(PROJECT)).items()
            if k.startswith("names.")
        }
    )
    assert sum(p.numel() for p in model.parameters()) == 460117
    return model.eval().requires_grad_(False)


def choices():
    letters, buf = lessons._press()
    ink = torch.frombuffer(bytearray(buf), dtype=torch.uint8).reshape(-1, 256)
    names = [[] for _ in ink]
    for letter, j in letters.items():
        names[j].append(ord(letter))
    assert all(names) and len(names) == 37729
    return ink, tuple(tuple(sorted(codes)) for codes in names)


def legal(logits, candidates):
    def value(name):
        a, b, c = scalar.split(name)
        return float(logits[a]) + float(logits[181 + b]) + float(logits[277 + c])

    if len(candidates) == 1:
        return candidates[0]
    return min(candidates, key=lambda name: (-value(name), name))


@torch.inference_mode()
def main():
    start = perf_counter()
    cg = data.bounds(8, False)
    if sha(PUBLIC / "protocol.md") != PROTOCOL or RECEIPT.exists() or TABLE.exists():
        raise ValueError("Require an unused registered projection")
    model = projection()
    before = perf_counter()
    pics, alphabet = choices()
    total = Counter()
    patches = bytearray()
    assert scalar.RADIX == (181, 96, 64)
    began = perf_counter()
    for offset in range(0, len(pics), 256):
        scores = model(pics[offset : offset + 256].float() / 255)
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Nonfinite logits")
        idx, confidence = scalar.modes(scores)
        assert torch.isfinite(confidence).all()
        for i, digits in enumerate(idx.tolist()):
            j = offset + i
            accepted = alphabet[j]
            expected = scalar.join(digits)
            allowed = legal(scores[i], accepted)
            kind = "ambiguous" if len(accepted) > 1 else "unique"
            total[kind] += 1
            total["different_" + kind] += int(expected != allowed)
            assert allowed in accepted
            if kind == "ambiguous" or expected != allowed:
                patches.extend(FORMAT.pack(j, expected, allowed))
    finish = perf_counter()
    assert (
        len(patches) == FORMAT.size * (total["ambiguous"] + total["different_unique"])
        and total["ambiguous"] == 214
    )
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with TABLE.open("xb") as stream:
        stream.write(patches)
    files = [
        PROJECT,
        TABLE,
        Path("models/glyph-stream/lessons/aliases.json"),
        *(lessons.FILES / name for name in ("unambiguous.i32", "paint.u8")),
    ]
    cost = data.receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        RECEIPT,
        dict(
            code=sha(__file__),
            bindings={
                str(f): sha(f)
                for f in (
                    "radial/stream_scalar.py",
                    "radial/stream_visual_encoder.py",
                    "equisymbol/lessons.py",
                )
            },
            protocol=PROTOCOL,
            counts=dict(total),
            timings=dict(restore=before - start, ink=began - before, compute=finish - began),
            bytes={f.name: f.stat().st_size for f in files},
            digests={f.name: sha(f) for f in files},
            cost=cost,
        ),
    )
    print("terminal", sha(RECEIPT), sha(TABLE)[:8], dict(total), flush=True)


if __name__ == "__main__":
    main()
