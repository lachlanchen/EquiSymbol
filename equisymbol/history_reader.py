"""Read ordered illustrations from the user's local catalogue on one visual trunk."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from . import visual_reader

REPORTS = visual_reader.RECEIPT.parent.parent / "script-history"
MODEL = (
    Path(__file__).resolve().parents[1]
    / ".local/stream-v1/script-history/remove.safetensors"
)


def checked(path: Path, expected: str):
    data = path.read_bytes()
    if not expected or sha256(data).hexdigest() != expected:
        raise ValueError(f"Different history material at {path.name}")
    return json.loads(data)


@dataclass(frozen=True)
class Edition:
    base: str
    revision: str
    parent: str
    weights: str
    size: int
    research: bool

    @classmethod
    def read(cls, result, update, root=REPORTS):
        assessment = checked(root / "result.json", result)
        seal = checked(root / "freeze.json", assessment["freeze"])
        _, earlier, _, removed = seal["inputs"]
        if removed != update:
            raise ValueError("The measured update differs")
        fit = checked(root / "remove.json", removed)
        if (
            fit["parent"] != earlier
            or fit["arm"] != "remove"
            or fit["parameters"] != 6225920
            or fit["order"]["steps"] != 1024
            or fit["initial"] == fit["terminal"]
        ):
            raise ValueError("Unrecognized history update")
        original = checked(root.parent / "visual-library/fit.json", earlier)
        if original["terminal"] != fit["initial"]:
            raise ValueError("Wrong starting point")
        return cls(
            original["gpu"]["base"]["sha256"],
            original["gpu"]["revision"],
            original["weights"],
            fit["weights"],
            fit["weight_bytes"],
            assessment["decision"]["passed"] is True,
        )

    def restore(self, reader):
        import torch
        from safetensors.torch import load
        from .visual_dialogue.network import Update

        if not (
            self.base == reader.model.about["base"]
            and self.revision == reader.model.about["revision"]
            and self.parent == reader.about["weights"]
        ):
            raise ValueError("Different visual backbone or book weights")
        raw = MODEL.read_bytes()
        if len(raw) != self.size or sha256(raw).hexdigest() != self.weights:
            raise ValueError("Wrong history weights")
        state = load(raw)
        if any(
            t.dtype != torch.float32 or not torch.isfinite(t).all()
            for t in state.values()
        ):
            raise ValueError("Invalid history tensor")
        net = Update(reader.model.trunk)
        net.load_state_dict(state, strict=True)
        if sum(t.numel() for t in net.parameters()) != 6225920:
            raise ValueError("Unexpected history parameter count")
        return net.eval().requires_grad_(False).to(reader.model.trunk.device)


class History:
    """Borrow the library, trunk and page/inline weights for the enclosing session."""

    def __init__(self, reader, update, edition):
        from .visual_dialogue.reference import Reader

        self.model, self.book = reader.model, reader.book
        # Scanned plates and mixed pages keep their originally measured updates.
        self.update, self.writer = reader.update, reader.writer
        self.reader = reader
        self.about = dict(reader.about)
        self.about["history"] = dict(
            weights=edition.weights,
            parameters=6225920,
            operation="catalogue originals",
            research_passed=edition.research,
        )
        self.about["extra_parameters"] += 6225920
        self.history = Reader(self.model, self.book, update, self.about)

    def consult(self, question, *, mixed=False, **options):
        target = self.reader if mixed else self.history
        return target.consult(question, mixed=mixed, **options)


@contextmanager
def open_history(edition, device="cpu"):
    with visual_reader.open_reader(device, books=True) as (model, reader):
        yield model, History(reader, edition.restore(reader), edition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    parser.add_argument("--port", type=int, default=8193)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--qualification", help="Expected browser report SHA-256")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port between 1024 and 65535")
    path = REPORTS / "browser.json"
    if not path.is_file():
        parser.error("No tested history edition installed")
    record = checked(path, args.qualification or sha256(path.read_bytes()).hexdigest())
    edition = Edition.read(record["result"], record["trained"])
    if record["combined"] != sha256(visual_reader.RECEIPT.read_bytes()).hexdigest():
        parser.error("The combined edition has changed")
    recommendation = record["recommendation"]["auto" if args.automatic else "explicit"]
    print(
        "History mode",
        "qualified" if edition.research and recommendation else "experimental",
        flush=True,
    )
    from .visual_dialogue.web import Studio
    from .visual_dialogue.automatic import Reader

    with open_history(edition, args.device) as (model, books):
        auto = Reader.load(books, record["choice"]) if args.automatic else None
        with Studio(args.port, model, library=books, automatic=auto) as server:
            print(
                f"http://127.0.0.1:{server.server_port}/?sample=water&lang=zh",
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
