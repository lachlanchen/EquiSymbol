"""Second construction of all candidate scores, choices and returned pixels."""

from __future__ import annotations
from itertools import product
import sys
from zipfile import ZipFile
import numpy as np
from scipy.optimize import linear_sum_assignment
from equisymbol.visual_dialogue import gap_decision as g
from radial.stream_folio import Folio
from . import study as s, material as m, emit
from .source import c

READERS = ("meaning", "permutation")
DECODERS = ("independent", "distinct")
STRATEGIES = (
    "bridge",
    "paths",
    "forward",
    "reverse",
    "filled",
    "open",
    "centred_filled",
    "centred_open",
    "isolated",
    "exchange",
)
LENSES = ("sans", "serif")


def release(meta, output):
    files = [
        emit.RESULTS / emit.name(*key) for key in product(s.SPLITS, LENSES, READERS)
    ]
    if (list(READERS), list(DECODERS), list(STRATEGIES), list(LENSES)) != (
        output["readers"],
        output["decoders"],
        output["policies"],
        output["faces"],
    ):
        raise ValueError("Mismatched labels")
    if sorted(output["files"]) != sorted(k.name for k in files):
        raise ValueError("Incomplete release")
    for k in files:
        c.check(k, output["files"][k.name])
    for split in s.SPLITS:
        c.check(s.W / (split + ".txt"), meta["sources"][split])
    for path in (split + ".npz" for split in s.SPLITS):
        c.check(m.FIELDS / path, meta["files"][path])
    for path in (face + ".zip" for face in LENSES):
        c.check(m.FIELDS / path, meta["files"][path])


def pictures(sheets, j):
    face = LENSES[j]
    seen = {}
    with ZipFile(m.FIELDS / (face + ".zip")) as records:
        for data in sheets:
            codes = data["address_" + face].ravel()
            for term, digest in zip(
                data["phrases"].ravel().tolist(), codes.tolist(), strict=True
            ):
                if term not in seen:
                    png = records.read(digest.decode() + ".png")
                    if c.digest(png) != digest.decode() or Folio.read(
                        png
                    ) != g.print_cells(term, j):
                        raise ValueError("Altered reply pixels")
                    seen[term] = digest
                if digest != seen[term]:
                    raise ValueError("Altered address")
        if len(set(seen.values())) != len(records.namelist()):
            raise ValueError("Unaccounted strip")
    return len(seen)


def replay(terms, sizes):
    """Compute the centred and raw scores from elementary observations, by NumPy."""
    labels = np.repeat(np.arange(len(sizes)), sizes)
    n = len(labels)
    if (
        terms.shape != (n + len(sizes), 10, 4, 4)
        or terms.dtype != np.float64
        or not np.isfinite(terms).all()
    ):
        raise ValueError("Invalid measurements")
    following = np.arange(n) + 1
    start = 0
    for length in sizes:
        following[start + length - 1] = start
        start += int(length)
    cost = terms.sum(axis=-1)
    direct = cost[:n]
    null = cost[n:][labels]
    centred = direct - null
    both = direct[:, :, :2].mean(-1)
    both0 = null[:, :, :2].mean(-1)
    bridge = both - both0
    return np.stack(
        [
            bridge,
            both,
            centred[:, :, 0],
            centred[:, :, 1],
            direct[:, :, 2],
            direct[:, :, 3],
            centred[:, :, 2],
            centred[:, :, 3],
            both0,
            bridge[following],
        ],
        -1,
    )


def check(sample, data, f):
    answers = sample["answers"]
    sizes = data["sizes"]
    scores = sample["scores"]
    n = int(sizes.sum())
    if (
        scores.shape != (n, 10, 10)
        or answers.shape != (n, 10, 2)
        or answers.dtype != np.uint8
        or answers.max() > 9
    ):
        raise ValueError("Missing or invalid choice")
    z = replay(sample["terms"], sizes)
    residual = np.abs(z - scores).max()
    if not residual <= 1.0e-10:
        raise ValueError("Score error")
    if not np.array_equal(np.argmax(scores, axis=1), answers[:, :, 0]):
        raise ValueError("Choice error")
    start = 0
    for length in sizes:
        sl = slice(start, start + length)
        for policy, a in enumerate(np.moveaxis(scores[sl], -1, 0)):
            assigned = answers[sl, policy, 1].astype(int)
            if len(set(assigned)) != length or not np.array_equal(
                linear_sum_assignment(a, maximize=True)[1], assigned
            ):
                raise ValueError("Distinct answer error")
        start += int(length)
    table = data["address_" + f]
    dest = table[np.repeat(np.arange(len(table)), sizes)[:, None, None], answers]
    if not np.array_equal(dest, sample["pictures"]):
        raise ValueError("Changed reply")
    return dict(
        max_drift=float(residual),
        scores=int(z.size),
        replies=int(answers.size),
        first_choice_disagreements=int(
            np.count_nonzero(z.argmax(1) != answers[:, :, 0])
        ),
        ties_at_top=((scores == scores.max(1, keepdims=True)).sum(1) > 1)
        .sum(0)
        .tolist(),
        answer_index=c.digest(answers.tobytes()),
        png_sequence=c.digest(dest.tobytes()),
    )


def main(pin):
    t = s.begin("seal")
    result, b = s.read("emit", pin)
    meta, extra = s.read("material", result["material"])
    b |= extra | s.bind(s.R / "seal.py")
    release(meta, result)
    audit = {}
    sheets = {split: m.dataset(meta, split) for split in s.SPLITS}
    count = [pictures(sheets.values(), j) for j in range(2)]
    for split, f, k in product(s.SPLITS, LENSES, READERS):
        path = emit.name(split, f, k)
        with np.load(emit.RESULTS / path, allow_pickle=False) as archive:
            audit[path] = check(dict(archive), sheets[split], f)
        print(path, audit[path]["max_drift"], flush=True)
    total = sum(v["replies"] for v in audit.values())
    release(meta, result)
    s.save(
        "seal",
        t,
        b,
        emissions=pin,
        material=result["material"],
        audit=audit,
        unique_strips_by_face=count,
        total=total,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
