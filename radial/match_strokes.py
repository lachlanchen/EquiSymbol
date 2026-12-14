"""Return pictures from an example alphabet, preserving the source stream and every uncertain cell.

The bank and query accept text, token files, uncut page images, single marks,
framed glyphs and a saved HTML or EQG stream. Use a fixed optical profile for
automatic replacements in its original bank. --forced is an explicit closed
inventory comparison. An unscreened bank returns its proposals separately
and leaves the query intact. A recognized mark inherits a bank reading only
if the bank provided one. Unknown images never acquire a placeholder label.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch

from radial import stream_lost_signs as lost
from radial import stream_image_dictionary as large
from radial import stream_token_marks as tokens
from radial.glyph_input import GlyphInput, Part, digest
from radial.stream_stroke_recurrence import HEADER, SCALARS, from_bytes
from radial.stream_typebank import Table


@dataclass(frozen=True)
class Rule:
    eye: str
    gallery: str
    rule: str
    cutoff: float
    # A profile only certifies a statistical experiment on a fixed population.
    # The hash lets a user distinguish that record from a local score threshold.
    study: str | None = None

    def __post_init__(self):
        for pin in (self.eye, self.gallery, self.study):
            if pin is not None and (
                not isinstance(pin, str)
                or len(pin) != 64
                or any(x not in "0123456789abcdef" for x in pin)
            ):
                raise ValueError("Expected a SHA-256 digest")
        if self.rule not in lost.MODES or self.eye is None or self.gallery is None:
            raise ValueError("Unknown replacement policy")
        a, b = (0, 1) if self.rule == "ratio" else (-1.001, 1.001)
        if (
            isinstance(self.cutoff, bool)
            or not isinstance(self.cutoff, (int, float))
            or not a <= self.cutoff <= b
        ):
            raise ValueError("Bad cutoff")


class Album:
    """One reference image per entry. Read without the input or bank labels."""

    def __init__(self, matcher, eye, bank):
        if not 2 <= len(bank) <= 4096:
            raise ValueError("Expected an alphabet with 2 to 4096 pictures")
        self.bank = bank.strip_labels()
        self.sha = self.bank.fingerprint
        self.eye = eye
        self.matcher = matcher
        self.table = Table(self.matcher.views(self.bank)["joint"])

    def read(self, query, *, profile=None, forced=False):
        if not len(query) or len(query) > 4096:
            raise ValueError("Supply one to 4096 questions")
        if profile is None:
            policy = ("forced", None) if forced else ("ratio", 1.0)
        else:
            if forced or profile.eye != self.eye or self.sha != profile.gallery:
                raise ValueError("Wrong profile for this bank, order or encoder")
            policy = (profile.rule, profile.cutoff)
        q = query.strip_labels()
        scored = self.table.predict(self.matcher.views(q)["joint"])
        if self.table.recover(scored) != scored.addresses:
            raise ArithmeticError("Incorrect proposal address")
        picks = lost.proposals(scored)
        decision = lost.send(self.bank, q, picks, *policy)
        proposed = self.bank.take(scored.addresses)
        return decision, picks, proposed


def after(reply, bank, query, partner):
    """Attach readings only after verifying the selected pictures."""
    pictures, decoded = lost.read(bank.visual, query.visual, reply.wire)
    if reply.answer != pictures or decoded.ids != reply.ids:
        raise ValueError("Unbound picture answer")
    if len(reply.ids) != len(query.readings):
        raise ValueError("Unaligned result")
    cells = []
    for j, i in enumerate(reply.ids):
        source, k = (query, j) if i == len(bank.visual) else (bank, i)
        if i < 0 or pictures.cells[j] != source.visual.cells[k]:
            raise ValueError("Incompatible local index")
        cells.append(source.readings[k])
    text = None if None in cells else "".join(cells)
    return dict(
        cells=cells,
        text=text,
        native_ids=None if text is None else tokens.vocabulary().encode(text),
        qwen_ids=tokens.partner_bytes().encode(text) if partner and text is not None else None,
    )


def load(path, pin):
    if path is None:
        if pin is not None:
            raise ValueError("Provide the compact eye with its digest")
        return large.load(), large.PIN
    if not pin or path.stat().st_size != len(HEADER) + 4 * SCALARS:
        raise ValueError("Expected a verified compact eye")
    return from_bytes(path.read_bytes(), pin), pin


def settings(path):
    if path is None:
        return None
    if path.stat().st_size > 8192:
        raise ValueError("Oversized profile")
    item = json.loads(path.read_text())
    if (
        not isinstance(item, dict)
        or set(item) - {"eye", "gallery", "rule", "cutoff", "study"}
        or not {"eye", "gallery", "rule", "cutoff"} <= item.keys()
    ):
        raise ValueError("Incomplete or unknown profile fields")
    return Rule(**item)


def publish(dest, files, report):
    dest.parent.mkdir(parents=True, exist_ok=True)
    report["files"] = {name: digest(raw) for name, raw in files.items()}
    with TemporaryDirectory(dir=dest.parent, prefix=".strokes-") as temp:
        path = Path(temp) / "results"
        path.mkdir()
        for name, raw in files.items():
            (path / name).write_bytes(raw)
            if (path / name).read_bytes() != raw:
                raise ArithmeticError("Damaged glyph packet")
        (path / "result.json").write_text(
            json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        path.rename(dest)


def run(opts):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh output folder")
    start = perf_counter()
    engine = GlyphInput(release=opts.camera, device="cpu")
    bank = tokens.build(engine, opts.bank)
    query = tokens.build(engine, opts.query)
    profile = settings(opts.profile)
    prep = perf_counter()
    net, sha = load(opts.eye, opts.sha256)
    album = Album(net, sha, bank.visual)
    opened = perf_counter()
    answer, picks, proposal = album.read(query.visual, profile=profile, forced=opts.forced)
    picked = perf_counter()
    metadata = after(answer, bank, query, opts.qwen_output)
    policy = "forced" if opts.forced else "profile" if profile else "preview"
    entries = len(bank.visual)
    files = {"addresses.bin": answer.wire.packet}
    for name, g in (("query", query.visual), ("answer", answer.answer), ("nearest", proposal)):
        bundle = engine.export(engine.inspect(g), packet=opts.packet)
        files.update({name + f[5:]: raw for f, raw in bundle.items()})
    actions = [
        dict(
            position=i,
            nearest=p.index,
            cosine=p.cosine,
            lead=p.lead,
            tied=p.lead == 0,
            ratio=p.confidence("ratio"),
            action="source" if a == entries else "reference",
            address=a,
        )
        for i, (a, p) in enumerate(zip(answer.ids, picks, strict=True))
    ]
    report = dict(
        format="stroke-return.1",
        policy=policy,
        eye=sha,
        entries=entries,
        parameters=sum(w.numel() for w in net.net.parameters()),
        vectors=album.table.sha,
        calibration=vars(profile) if profile else None,
        bank=bank.index,
        query=query.index,
        bank_sha256=answer.wire.bank,
        input_sha256=answer.wire.query,
        answer_sha256=answer.answer.fingerprint,
        proposal_sha256=proposal.fingerprint,
        source_address=entries,
        packet_sha256=answer.wire.canonical,
        positions=actions,
        reading=metadata,
        seconds=dict(
            input=prep - start,
            load_and_enroll=opened - prep,
            match_and_return=picked - opened,
            export=perf_counter() - picked,
        ),
    )
    publish(dest, files, report)
    return dict(
        mode=policy,
        parameters=report["parameters"],
        entries=entries,
        input=len(answer.ids),
        retained=answer.ids.count(entries),
        text=metadata["text"],
        pictures=answer.answer.fingerprint,
        report=str(dest / "result.json"),
    )


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("bank", "query"):
        for ext in ("", "-tokens", "-bytes", "-qwen", "-stream", "-image", "-frame", "-glyph"):
            p.add_argument("--" + key + ext, dest=key, action=Part, metavar="FILE" if ext else "TEXT")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--packet", action="store_true", help="Also emit EQG files")
    p.add_argument(
        "--qwen-output", action="store_true", help="Encode a complete text projection locally"
    )
    p.add_argument("--eye", type=Path, help="Compact binary filter. Omit for the original encoder")
    p.add_argument("--sha256", help="Pinned digest of the compact filter")
    p.add_argument("--camera", help="Optional segmentation model digest")
    cfg = p.add_mutually_exclusive_group()
    cfg.add_argument("--forced", action="store_true", help="Assume every sign has an entry even on ties")
    cfg.add_argument("--profile", type=Path, help="Use a calibrated cutoff on the specified album")
    return p, p.parse_args(argv)


def main():
    p, opts = arguments()
    try:
        res = run(opts)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
