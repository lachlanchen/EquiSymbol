"""An illustrated answer from mixed typeset cells with a lossless source address."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import form_ink as ink
from .form_material import BASE, ROOT, read
from .form_reader import Answer, readout
from .trace_forms import Delivery, Edition, query
from .visual_faces import Faces

PREP = "e322f986fff3d697e73afd9a01dbe469cf3c0e5696d45007348dc7054855b0c6"
FOLDER = BASE / "faces"
MODEL = ROOT / "models/chronicle/faces/ink.gz"


class PrintReader:
    def __init__(self, edition, faces):
        self.edition = edition
        self.faces = faces

    @classmethod
    def load(cls, device="cpu", receive_only=False):
        meta = json.loads(read(FOLDER / "preparation.json", PREP))
        volume = Edition.load(device=device, receive_only=receive_only)
        faces = Faces.read(volume.prints.values(), MODEL.read_bytes(), meta["sha256"])
        return cls(volume, faces)

    def choose(self, originals, method="whole"):
        """The directory-only arm leaves the input to the network unchanged."""
        if method not in ("raw", "lookup", "whole"):
            raise ValueError("Unknown method")
        volume = self.edition
        model = volume.reader
        if model is None:
            raise ValueError("This receiver needs an address")
        if not originals:
            raise ValueError("Empty request batch")
        inputs = [self.faces.observe(v) if method == "whole" else ink.cells(v) for v in originals]
        scores, latent = model.encode(inputs)
        pos = scores.argmax(-1).tolist()
        directory = volume.board.directory
        if method == "raw":
            ids = [directory.find(v[p]) for v, p in zip(inputs, pos, strict=True)]
        else:
            ids = [self.faces.find(directory, v.cells[p]) for v, p in zip(originals, pos, strict=True)]
        keys, lists = model.compose(volume.board, ids, latent)
        return [readout(keys, i, row, logits) for i, row, logits in zip(pos, ids, lists, strict=True)]

    def deliver(self, source, *, packet=None, view=None):
        v = self.edition
        q = source.strip_labels()
        selected = packet is None
        if selected:
            a = self.choose([q])[0]
            if not a.stop:
                raise ValueError("No stopping decision")
            packet = v.channel.encode(a.position, a.addresses)
        at, fields, errors = v.channel.decode(packet, len(q))
        page = self.faces.find(v.board.directory, q.cells[at])
        if selected and ((at, page, fields) != (a.position, a.row, a.addresses) or any(errors)):
            raise ArithmeticError("Packet damaged during generation")
        b = Answer(at, page, fields, True, None)
        stream = b.return_stream(v.board, q, v.art)
        if stream.cells[0] != q.cells[at]:
            raise ArithmeticError("Source pixels changed")
        # Only the final delivery knows printed names and the optional lexicon.
        row = v.rows[page] if page is not None else None
        printed = self.faces.glyph(q.cells[at])
        redirected = printed is not None and printed != ink.visible(q.cells[at])
        display = None if row is None else dict(mandarin=row["pron"], english=row["meaning"])
        details = (
            []
            if row is None
            else [
                dict(
                    stage=ink.NAMES[j],
                    source=None if row["fields"][j] is None else v.refs[row["fields"][j]],
                )
                for j in fields
            ]
        )
        info = dict(
            schema="equiform/paired-print/1",
            edition="commons",
            mode="selected" if selected else "received",
            print_bank=PREP,
            view=view,
            pins=v.pins,
            question=q.fingerprint,
            position=at,
            zero_based=True,
            projection_changed=redirected,
            heading=row["head"] if row else None,
            page=page,
            exact_plate=v.identify(q.cells[at]) if row is None else None,
            authority=display,
            visible_cell=sha256(printed).hexdigest() if printed is not None else None,
            order=list(fields),
            fields=details,
            stop=True,
            channel=dict(hex=packet.hex(), corrected=list(errors)),
            input=[g.digest for g in q.cells],
            output=[g.digest for g in stream.cells],
        )
        return Delivery(q, stream, packet, info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--tokens", help="JSON list of native IDs")
    g.add_argument("--utf8", help="Hexadecimal bytes")
    g.add_argument("--sheet", type=Path)
    g.add_argument("--image", type=Path)
    g.add_argument("--glyphs", nargs="+", type=Path)
    p.add_argument(
        "--layout", choices=["auto", "vertical", "horizontal", "plain", "single"], default="auto"
    )
    p.add_argument("--packet", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.layout != "auto" and not args.image:
            raise ValueError("Layout applies only to --image")
        pkt = None
        if args.packet:
            if args.packet.stat().st_size != 46:
                raise ValueError("Expected 46 bytes")
            pkt = args.packet.read_bytes()
        else:
            import torch

            torch.set_num_threads(1)
        reader = PrintReader.load(receive_only=pkt is not None)
        q, _, view = query(reader.edition, args)
        result = reader.deliver(q, packet=pkt, view=view)
        meta = result.save(args.out)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(
        json.dumps(
            {
                k: meta[k]
                for k in (
                    "position",
                    "heading",
                    "authority",
                    "projection_changed",
                    "order",
                    "stop",
                    "files",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
