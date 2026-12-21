"""Read five fields with an observer-independent pen and allocator."""

from __future__ import annotations
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file
import torch
from . import amount_lens as lens, ink, receipts

ROOT = receipts.DEFAULT.parent / "detector-transfer"
CONDITIONS = {
    "outside": ("outside", "outside"),
    "inside": ("inside", "inside"),
    "new_assign": ("outside", "inside"),
    "new_pen": ("inside", "outside"),
}


def photo(data):
    """Avoid expanding an opaque RGB photograph and compositing it back onto white."""
    if not isinstance(data, bytes) or not 0 < len(data) <= 32 << 20:
        raise ValueError("Expected JPEG, PNG or WebP bytes up to 32 MiB")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as src:
            if (
                getattr(src, "n_frames", 1) == 1
                and max(src.size) <= 16384
                and min(src.size) > 0
                and src.width * src.height <= ink.MAX_PIXELS
                and src.mode == "RGB"
                and "transparency" not in src.info
            ):
                src.load()
                if src.getexif().get(274, 1) == 1 and "transparency" not in src.info:
                    return src
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError) as err:
        raise ValueError("Unreadable image") from err
    return ink.photo(data)


def sources(folder, detector, mode):
    if mode not in CONDITIONS:
        raise ValueError(mode)
    role, writing = CONDITIONS[mode]
    return dict(
        detector=Path(detector),
        pen=Path(folder) / ("pen-" + writing + ".safetensors"),
        assign=Path(folder) / ("assign-" + role + ".safetensors"),
    )


class Reader(receipts.Reader):
    @classmethod
    def load(
        cls,
        folder=ROOT,
        *,
        detector=receipts.DEFAULT / "detector.safetensors",
        device="cpu",
        mode="outside",
        expected=None,
    ):
        files = sources(folder, detector, mode)
        model = receipts.Machine()
        pins = {}
        for (k, path), layer in zip(
            files.items(), (model.detector, model.pen, model.allocate), strict=True
        ):
            pins[k] = sha256(path.read_bytes()).hexdigest()
            if expected is not None and pins[k] != expected[k]:
                raise ValueError("Wrong reader weights")
            layer.load_state_dict(load_file(path), strict=True)
        if not torch.equal(model.pen.code, lens.simplex(len(lens.ALPHABET) + 1)):
            raise ValueError("Incompatible alphabet")
        dev = torch.device(device)
        model.eval().to(device=dev, memory_format=torch.channels_last).requires_grad_(
            False
        )
        return cls(
            receipts.Compiled(model, dev),
            receipts.Printer(),
            mode,
            sum(p.numel() for p in model.parameters()),
            pins,
        )

    def page(self, image):
        with self.lock:
            result = self.compiled.evaluate(receipts.grey(image))
            return self.printer.form(image, result, False)

    def read(self, data):
        return self.page(photo(data))
