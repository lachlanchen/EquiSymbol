"""A centred two-coordinate visual decision, with a separate full ridge check."""

import sys
import numpy as np
from scipy.linalg import solve
from safetensors.numpy import save, load
from equisymbol.visual_dialogue import choice as a
from research.visual_dialogue import common as c
from . import choose as d, features

AUX = d.W / "controls.safetensors"
ARMS = ("choice", "geometry", "ordinary")
assert d.ID == a.ACTIONS


def weights(y, authored, augment=True):
    old = np.bincount(y[~authored], minlength=3)
    new = np.bincount(y[authored], minlength=3)
    if not old.min() or not new.min():
        raise ValueError("Missing action")
    return old.min() * np.where(
        authored,
        (0.25 if augment else 0.0) / new[y],
        (0.75 if augment else 1.0) / old[y],
    )


def ridge(x, y, w):
    """Minimise the weighted squared loss with an unpenalized intercept."""
    u = a.normalized(x)
    v = a.BASIS[y]
    centre = np.average(u, axis=0, weights=w)
    mean = np.average(v, axis=0, weights=w)
    z = u - centre
    g = (w[:, None] * z).T
    gram = g @ z
    gram.flat[:: len(gram) + 1] += 1.0
    slope = solve(gram, g @ (v - mean), assume_a="pos")
    return np.vstack((slope, mean - centre @ slope))


def dense(x, y, w):
    """Reconstruct with raw one-hot targets and an explicit intercept column."""
    u = a.normalized(x)
    z = np.column_stack((u, np.ones(len(x))))
    gram = z.T @ (w[:, None] * z)
    gram.flat[:: len(gram) + 1] += 1.0
    gram[-1, -1] -= 1.0
    b = z.T @ (w[:, None] * np.eye(3)[y])
    return np.linalg.solve(gram, b)


def parity(x, mod, extra):
    left = a.contrasts(x, mod)
    right = a.normalized(x) @ extra[:-1] + extra[-1]
    right -= right.mean(axis=1, keepdims=True)
    err = float(np.max(np.abs(left - right)))
    disagree = int(np.count_nonzero(left.argmax(1) != right.argmax(1)))
    if not np.isfinite(err) or err > 2.0e-8:
        raise ValueError("Shift-equivalent ridge solutions disagree")
    return dict(error=err, disagree=disagree)


def learn(x, y, authored, augment):
    w = weights(y, authored, augment)
    mod = ridge(x, y, w)
    extra = dense(x, y, w)
    check = parity(x, mod, extra)
    check.update(
        weight=np.bincount(y, weights=w).tolist(), parameters=mod.size, full=extra.size
    )
    return mod, extra, check


def tensors(checksum):
    raw = c.check(AUX, checksum).read_bytes()
    return load(raw)


def release(pin, plan, source):
    rec = c.read(d.E / "fit.json", pin)
    if rec["bindings"] != features.pins(plan, source):
        raise ValueError("Unexpected fit bindings")
    c.verify(rec["bindings"])
    c.check(a.PATH, rec["weights"])
    c.check(AUX, rec["controls"])
    c.check(d.E / "fit-features.json", rec["features"])
    return rec


def main(plan, source, representation):
    start = c.start()
    roster = d.inputs(source, "fit")
    info, meta, h, g = features.restore("fit", representation, plan, source)
    for j, (r, q) in enumerate(zip(roster, meta, strict=True)):
        assert (
            j == q["i"]
            and r["key"] == q["key"]
            and q["rgb"]
            and r["pictures"] == {q["view"]: q["rgb"]}
        )
    y = np.array([a.ACTIONS.index(r["action"]) for r in roster])
    authored = np.array([r["source"] == "instruction" for r in roster])
    checks = {}
    arrays = {}
    for name in ARMS:
        mod, extra, checks[name] = learn(
            g if name == "geometry" else h, y, authored, name != "ordinary"
        )
        arrays[name] = mod
        arrays[name + "-dense"] = extra
        print(name, checks[name], flush=True)
    buf = save(dict(choice=arrays.pop("choice")))
    primary = c.install(a.PATH, lambda f: f.write(buf))
    rest = c.install(AUX, lambda f: f.write(save(arrays)))
    assert np.array_equal(a.Choice.load(primary).head, load(buf)["choice"])
    packed = tensors(rest)
    for k, v in arrays.items():
        assert np.array_equal(v, packed[k])
    done = dict(
        bindings=info["bindings"],
        features=representation,
        weights=primary,
        bytes=len(buf),
        controls=rest,
        model=info["model"],
        checks=checks,
        cost=c.cost(start),
    )
    print(c.save(d.E / "fit.json", done))


if __name__ == "__main__":
    main(*sys.argv[1:])
