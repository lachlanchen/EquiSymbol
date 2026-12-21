"""Try an optical subject reader with the public historical glyph atlas.

Supply a photographed question, native tokens, glyphs, or ordinary text.
The model observes the pixels of the request before it can open an entry.
No generative language checkpoint is required.
"""

from contextlib import contextmanager
from hashlib import sha256
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load

from . import read_illustrated
from .reading import Segment
from .visual_dialogue import (
    illustrated_reading as r,
    atlas_book,
    order_paths,
    visual_order,
    subject,
    subject_patches,
    subject_role,
    volume,
)

ROOT = volume.BASE / "models/glyph-stream/visual-subject-role"
RUN = r.FILES / "visual-subject-role"


class OpticalFocus(subject.Locator):
    """An edge displacement can leave readable ink without a reliable match."""

    def read(self, photograph, *, identify=True):
        try:
            return super().read(photograph, identify=identify)
        except ValueError as e:
            if not identify or str(e) != "Point outside photograph":
                raise
            return super().read(photograph, identify=False)


def trained(name, fit_pin):
    if name not in ("local", "global", "group"):
        raise ValueError("Unknown pointer")
    meta = r.metadata(RUN / (name + ".json"), fit_pin)
    if meta["stage"] != name or meta["steps"] != 18432:
        raise ValueError("Incomplete training")
    f = ROOT / (name + ".safetensors")
    raw = f.read_bytes()
    if sha256(raw).hexdigest() != meta["weights"]:
        raise ValueError("Unexpected weights")
    net = subject_role.network(name)
    net.load_state_dict(load(raw), strict=True)
    return net.eval().requires_grad_(False)


def restore(name, fit_pin=None):
    point = read_illustrated.weights()
    if name == "point":
        reader, caption, direction = r.optics(point, small=True)
        return OpticalFocus(reader.network, reader.alphabet), caption, direction, point
    if not fit_pin:
        from .focus_release import FITS

        fit_pin = FITS[name]
    net = trained(name, fit_pin)
    old = r.metadata(r.STUDY / "fit.json", point)
    digest = r.metadata(r.STUDY / "alphabet.json", old["alphabet"])["digest"]
    alphabet = subject_patches.restore(r.CACHE, digest)
    meta = r.metadata(r.FILES / "local-illustrations/networks.json", r.NETWORKS)[
        "networks"
    ]

    def load_model(role, cls):
        return order_paths.load_model(
            cls, order_paths.ROOT / (role + ".safetensors"), meta[role]["sha256"]
        )

    return (
        OpticalFocus(net, alphabet),
        load_model("caption", visual_order.Caption),
        load_model("direction", order_paths.Direction),
        fit_pin,
    )


@contextmanager
def opened(pointer="group", *, fit_pin=None):
    torch.set_num_threads(1)
    item, caption, order, pin = restore(pointer, fit_pin)
    with atlas_book.open_book("commons") as book:
        reader = r.Reader(
            r.OpticalInput(), item, caption, book, "commons", "local", direction=order
        )
        reader.about.update(pointer=pointer, fit=pin)
        yield reader


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pointer", default="group", choices=("group", "local", "global", "point")
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="A new folder for the drawing sequence and evidence",
    )
    for key in ("text", "tokens", "glyphs", "image"):
        p.add_argument("--" + key, dest="parts", action=Segment, metavar="VALUE")
    args = p.parse_args(argv)
    if not args.parts or args.out.exists():
        p.error("Supply a question and a new output directory")
    if len(args.parts) > 1 and any(t == "--image" for t, _ in args.parts):
        p.error("A photographed question must stand alone")
    return args


def main(argv=None):
    args = arguments(argv)
    with opened(args.pointer) as reader:
        data = read_illustrated.invoke(reader, args)
    print(json.dumps(dict(data, pointer=args.pointer), ensure_ascii=False))


if __name__ == "__main__":
    main()
