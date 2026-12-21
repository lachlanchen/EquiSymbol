"""Complete a line of Chinese print by selecting and returning one supplied glyph strip."""

from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import torch
from radial.stream_folio import Folio
from .read_gap import Reader, Scan, publish
from .visual_dialogue import idiom_paths as p, ink


def locate(scan, length):
    """Find one visible run of square placeholders with no help from an answer."""
    possible = {ink.letter("□", style).anonymous().digest for style in (True, False)}
    ii = [
        j
        for j, cell in enumerate(scan.marks.cells)
        if cell.anonymous().digest in possible or scan.names[j] == "□"
    ]
    if len(ii) != length or ii[-1] - ii[0] + 1 != length:
        raise ValueError(
            "Use one unbroken run of □ or give --slot as the first position to replace"
        )
    return ii[0] + 1


def field(line, first, length, width, addresses):
    if (
        not isinstance(first, int)
        or isinstance(first, bool)
        or not 1 <= first <= len(line) - length + 1
        or not 0 < length <= width
    ):
        raise ValueError("The proposed replacement does not fit in the current line")
    left = (width - length) // 2
    start = first - 1 - left
    p = len(addresses)
    result = [
        addresses.get(line[k], 0) if 0 <= k < len(line) else p
        for k in range(start, start + width)
    ]
    result[left : left + length] = [0] * length
    return result


@torch.inference_mode()
def complete(reader: Reader, scan: Scan, bank: list[Scan], first=None):
    if not 1 <= len(bank) <= 256 or len({len(choice.marks) for choice in bank}) != 1:
        raise ValueError("Supply 1 to 256 choices with equal glyph lengths")
    length = len(bank[0].marks)
    if not 1 <= length <= 16:
        raise ValueError("Each choice may have 1 to 16 glyphs")
    if first is None:
        first = locate(scan, length)
    width = reader.net.shape.steps
    ids = reader.palette.ids
    x = field(scan.names, first, length, width, ids)
    y = [[ids.get(ch, 0) for ch in candidate.names] for candidate in bank]
    known = [sum(i != 0 for i in word) for word in y]
    visible = defaultdict(list)
    for j, row in enumerate(y):
        visible[tuple(row)].append(j + 1)
    xx = torch.tensor([x, [reader.palette.n] * width])
    # All fields use the dominant typeface of the line. Return the
    # actual selected marks, including shapes the reader cannot identify.
    table = reader.encoded[int(scan.serif)]
    terms = []
    for offset in range(0, len(bank), 16):
        yy = torch.tensor([y[offset : offset + 16]] * 2)
        terms.append(p.read(reader.net, table, xx, yy))
    all_terms = torch.cat(terms, 1)
    ratings = p.policies(all_terms[:1], all_terms[1:])[0]
    if not torch.isfinite(ratings).all():
        raise ArithmeticError("An option has no finite decision")
    order = ratings[:, 0].argsort(descending=True, stable=True).tolist()
    j = order[0]
    proposal = bank[j].marks.strip_labels()
    line = list(scan.marks.cells)
    line[first - 1 : first - 1 + length] = proposal.cells
    out = Folio(tuple(line))
    reasons = []
    for rank, i in enumerate(order, 1):
        reasons.append(
            dict(
                choice=i + 1,
                rank=rank,
                known=known[i],
                reading=bank[i].names,
                picture=bank[i].marks.fingerprint,
                bridge=float(ratings[i, 0]),
                forward=float(ratings[i, 2]),
                reverse=float(ratings[i, 3]),
                path_contributions=all_terms[0, i, :2].tolist(),
                isolated_contributions=all_terms[1, i, :2].tolist(),
            )
        )
    decision = dict(
        first=first,
        width=length,
        selected=j + 1,
        reading=bank[j].names,
        unknown_context=x.count(0) - length,
        missing_in_choices=any(h != length for h in known),
        collisions=[list(group) for group in visible.values() if len(group) > 1],
        tie=int((ratings[:, 0] == ratings[j, 0]).sum()) > 1,
        proposals=reasons,
    )
    return out, proposal, decision


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    kinds = ("text", "tokens", "glyphs", "image")
    for k in kinds:
        source.add_argument("--" + k)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--choices", nargs="+", help="Equal-length phrases, in order")
    group.add_argument("--strips", nargs="+", help="Equal-length .eqg glyph packets")
    group.add_argument("--pictures", nargs="+", help="Equal-length glyph images")
    ap.add_argument(
        "--slot", type=int, help="First position to replace, counted from one"
    )
    ap.add_argument("--serif", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reader = Reader.load()
    mode = next(x for x in kinds if getattr(args, x) is not None)
    scan = reader.view(mode, getattr(args, mode), args.serif)
    bank_mode = "text" if args.choices else ("image" if args.pictures else "glyphs")
    bank = [
        reader.view(bank_mode, p, scan.serif)
        for p in (args.choices or args.strips or args.pictures)
    ]
    result = publish(args.out, scan, complete(reader, scan, bank, args.slot))
    choice = result["gap"]
    print(
        json.dumps(
            dict(
                selected=choice["selected"],
                reading="".join(c or "□" for c in choice["reading"]),
                incomplete=choice["missing_in_choices"],
                tie=choice["tie"],
                collisions=choice["collisions"],
                answer=str(args.out / "answer.eqg"),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
