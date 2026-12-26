"""Rebuild the two-layer estimates in a new CPU process on training views."""

from collections import Counter
from hashlib import sha256
import sys
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import ordered_axes as a, page_phase as phase
from research.twin_print import study as first
from . import fit, study as s


def scalar(net, obs):
    vals = []
    for o in (obs, obs[::-1]):
        p = np.clip((o - net.centre) / net.scale, -6.0, 6.0).reshape(-1)
        for i in (0, 2, 4):
            p = np.tanh(np.sum(p[None, :] * net.layers[i], 1) + net.layers[i + 1])
        vals.append(p)
    return [(vals[0][0] + vals[1][0]) / 2, (vals[0][1] - vals[1][1]) / 2]


def main(pin):
    t = s.begin("restore")
    state = s.read("fit", pin)
    net = a.Model.load(s.MODEL, state["state"])
    data = first.read("pairs", state["pairs"])
    bound = state["bindings"] | s.bind(s.path("fit"), s.MODEL, s.R / "restore.py")
    err = 0.0
    checks = Counter()
    seen = sha256()
    for index, (_, _, _, square, pages) in enumerate(fit.sheets(data, maximum=2)):
        for j, page in enumerate(pages):
            flipped = page.transpose(Image.Transpose.TRANSPOSE)
            u, _ = a.features(page)
            v, _ = a.features(flipped)
            assert np.array_equal(u, v[::-1])
            x, y = net.predict(u)
            assert net.predict(v) == (x, -y)
            for other in (state["checks"][index][j], scalar(net, u)):
                err = max(err, float(np.max(np.abs(np.asarray(other) - (x, y)))))
            for image in (page, flipped):
                changed, inv, report = net.read(image)
                assert report["positive"] == (
                    x > 0 and (y if image is page else -y) > 0
                )
                assert (
                    inv.recover(changed) if inv else changed
                ).tobytes() == image.tobytes()
                checks["input"] += 1
                checks["rotated"] += image is flipped
                checks["changed"] += inv is not None
                checks["square"] += square > 0
                seen.update(bytes.fromhex(phase._sha(image)))
                seen.update(bytes.fromhex(phase._sha(changed)))
    assert err < 1e-10 and checks["input"] == 64
    s.publish(
        "restore",
        t,
        bound,
        fit=pin,
        records=checks,
        error=err,
        passed=True,
        images=seen.hexdigest(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
