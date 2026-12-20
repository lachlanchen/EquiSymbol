"""Build the isolated reference alphabet. No named photographs or glosses."""

import sys
import numpy as np
from equisymbol.visual_dialogue import shape_names as net
from . import choose as d
from .choose import c

ASSET = d.W / "shapes.npz"
ALPHABET = d.E / "alphabet.json"


def pins(pin):
    return {
        **d.verify(pin)["bindings"],
        str(d.SOURCE): pin,
        **c.pins([d.R / "alphabet.py", "equisymbol/visual_dialogue/shape_names.py"]),
    }


def build(pin):
    start = c.start()
    files = pins(pin)
    details = d.verify(pin)
    names = c.read(d.W / "names.json", details["files"]["alphabet"])
    assert len(set(names)) == len(names) == details["alphabet"]
    labels, faces, shapes = zip(*net.printed(names))
    arrays = dict(
        names=np.array(list(map(ord, labels)), np.int32),
        face=np.asarray(faces),
        shapes=np.stack(shapes),
    )
    p = c.install(ASSET, lambda stream: np.savez_compressed(stream, **arrays))
    cache = net.Alphabet.load(c.check(ASSET, p))
    assert labels == cache.names and np.array_equal(arrays["shapes"], cache.shapes)
    receipt = dict(
        bindings=files,
        source=pin,
        shapes=p,
        bytes=ASSET.stat().st_size,
        names=len(names),
        available=len(set(labels)),
        forms=len(labels),
        ambiguous=len(cache.aliases),
        array_bytes=sum(x.nbytes for x in (cache.shapes, cache.face, cache.keys)),
        renderer=net.cv2.__version__,
        cost=c.cost(start),
    )
    print(
        "sealed",
        c.save(ALPHABET, receipt),
        {k: v for k, v in receipt.items() if k != "bindings"},
    )


def load(pin):
    p = c.read(ALPHABET, pin)
    if p["bindings"] != pins(p["source"]):
        raise ValueError("Unbound alphabet")
    return net.Alphabet.load(c.check(ASSET, p["shapes"]))


if __name__ == "__main__":
    build(*sys.argv[1:])
