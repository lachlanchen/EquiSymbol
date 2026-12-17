"""One reading path for unsegmented images and already separated marks."""

from pathlib import Path
import json

from safetensors.torch import load_file
from .drawing_stream import Reader as Stream
from .phrase_system import System, verified
from .visual_boundaries import Boundaries
from .visual_roles import Reader, Update, ENTRIES


class Illustrated(Stream):
    @classmethod
    def load(cls, manifest, pin, *, device="cpu"):
        path = verified(Path(manifest), pin)
        info = json.loads(path.read_bytes())
        if info.get("format") != "equisymbol.illustrated.reader.v1":
            raise ValueError("Expected an illustrated reader")

        def asset(key):
            f = info["files"][key]
            target = verified(path.parent / f["path"], f["sha256"])
            if target.stat().st_size != f["bytes"]:
                raise ValueError("Incorrect asset size")
            return target, f["sha256"]

        reader = System.load(*asset("reader"), device=device, capture=False)
        eye = Boundaries.restore(*asset("detector"), device=device)
        extra = 0
        if "adapter" in info["files"]:
            update = Update()
            update.load_state_dict(load_file(asset("adapter")[0]), strict=True)
            update.eval().requires_grad_(False).to(device)
            extra = sum(p.numel() for p in update.parameters())
            if extra != ENTRIES:
                raise ValueError("Unexpected weight count")
            # Change the shared execution path for both kinds of input.
            reader.attention = Reader(reader.attention, update)
        total = reader.inventory()["total"] + sum(p.numel() for p in eye.parameters()) + extra
        if total != info["entries"]:
            raise ValueError("Unexpected visual model size")
        layer = cls(reader, eye, info["threshold"], "pooled")
        layer.entries = total
        return layer

    def separate(self, question, source):
        """Expose the actual intermediate state for input already in reading order."""
        return self.base.separated(question, source)
