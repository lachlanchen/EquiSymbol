"""Open the local receipt reader, or turn several photographs into review folders.

All trained assets come from the versioned model tree. Neither a private page
reader nor a GPU writer is required. Receipt readings need visual verification.
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from typing import Iterable

import torch

import ilm_client
from .document_eye import placed, room, till


class LocalCounter:
    """The page workspace uses only these two attributes for a receipt."""

    writer = None
    about = {"writer": False, "shelf": False, "modes": ["receipt"], "only": "receipt"}


def workspace(reader):
    net = LocalCounter()
    if getattr(getattr(reader, "model", None), "condition", None) == "set":
        net.about = dict(net.about, total_only=True)
    return room.Workspace(net, till=reader)


@dataclass
class Reader:
    """A single reusable CPU reader. Each call returns an ordinary verified Reply."""

    engine: till.Reader

    @classmethod
    def load(cls, *, total_only=False):
        return cls(till.Reader.load("cpu", total_only=total_only))

    def __call__(self, picture: bytes | Path) -> ilm_client.Reply:
        item = ilm_client._item(picture)
        if item["kind"] not in ("photo", "eqp"):
            raise ValueError("Supply a single image or positioned glyphs")
        result = workspace(self.engine).amounts(placed.item(item))
        # Apply the same checks to local calls and responses over the wire.
        return ilm_client._checked(result)

    def batch(self, pictures: Iterable[Path], out: Path):
        """Write each verified item once. A rejected picture keeps its ordinal."""
        out = Path(out)
        out.mkdir(mode=0o700, exist_ok=False)
        errors = 0
        with (out / "review.jsonl").open("x", encoding="utf8") as index:
            for ordinal, path in enumerate(pictures, 1):
                key = f"{ordinal:06d}"
                record = {"ordinal": ordinal, "input": path.name}
                try:
                    raw = ilm_client._load(path, 32 << 20)
                    if not isinstance(raw, bytes):
                        raise ValueError("Supply an image or EQP")
                    record["sha256"] = sha256(raw).hexdigest()
                    response = self(raw)
                except (OSError, ValueError, ilm_client.ReadingError) as e:
                    errors += 1
                    record.update(state="rejected", reason=str(e))
                else:
                    temp = response.save(out / (key + ".partial"))
                    proof = sha256((temp / "record.json").read_bytes()).hexdigest()
                    temp.rename(out / key)
                    item = response.record
                    record.update(
                        state="review",
                        folder=key,
                        record_sha256=proof,
                        values=item["values"],
                        stop=item["stop"],
                        fields={r["name"]: r["status"] for r in item["fields"]},
                    )
                json.dump(record, index, allow_nan=False)
                index.write("\n")
                index.flush()
        return errors


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path, nargs="*", help="JPEG, PNG, WebP or EQP")
    p.add_argument(
        "--total",
        action="store_true",
        help="Only the printed total, using locally trained extra weights",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Verify all trained weights and exit"
    )
    mode.add_argument(
        "--port", type=int, help="Serve the local browser on this port (default 8269)"
    )
    mode.add_argument(
        "--out", type=Path, help="New review folder for a batch of pictures"
    )
    a = p.parse_args(argv)
    if bool(a.images) != bool(a.out):
        p.error("For a batch supply --out DIR and one or more images")
    if a.port is not None and not 1024 <= a.port <= 65535:
        p.error("Choose a port between 1024 and 65535")
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        reader = Reader.load(total_only=a.total)
    except FileNotFoundError:
        if a.total:
            p.error(
                "The locally trained total reader is unavailable. Omit --total for the public five-field release."
            )
        raise
    if a.check:
        print(
            json.dumps(
                {
                    "device": "cpu",
                    "reader": reader.engine.model.condition,
                    "weights": reader.engine.model.pins,
                }
            )
        )
    elif a.out is not None:
        rejected = reader.batch(a.images, a.out)
        print(
            f"{len(a.images) - rejected} to review, {rejected} rejected. Open {a.out / 'review.jsonl'}"
        )
        return int(rejected != 0)
    else:
        room.serve(workspace(reader.engine), a.port or 8269)
    return 0


if __name__ == "__main__":
    sys.exit(main())
