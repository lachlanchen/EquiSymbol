"""Compile one Motion displacement and check every reconstructed coordinate."""

import sys

from safetensors.torch import load_file, save
import torch

from equisymbol import context_weights as weights
from research.turn_memory import learning
from . import study as s, fit
from .study import c

DATA = "displacement.safetensors"
BASE = learning.STATE
FULL = learning.s.W / "motion.safetensors"


def original():
    release = learning.s.read("release", s.RELEASE)
    assert release["verified"] and release["arm"] == "motion"
    m = c.read(learning.s.W / "reader.json", release["reader"])["weights"]
    assert m["joint"] == s.PIN and len(m["bank"]) == 8
    q = c.read(learning.ROOT / "release.json", m["joint"])
    return m, q["arms"]["joint"]


def encode(base, final):
    assert base.keys() <= final.keys()
    parts = {}
    for k, v in final.items():
        if k in base and weights.compressed(v):
            parts["packed." + k], parts["unit." + k] = weights.pack(base[k], v)
        else:
            parts["whole." + k] = v.contiguous()
    return parts


def certify(base, motion, packed):
    other = weights.decode(base, packed, motion)
    limits = []
    count = columns = exact = added = empties = blocks = 0
    diffs = total = 0.0
    for k, v in motion.items():
        x = other[k]
        count += v.numel()
        if k not in base or not weights.compressed(v):
            assert torch.equal(x, v)
            exact += v.numel()
            if k not in base:
                added += v.numel()
            continue
        columns += v.numel()
        y = (v.double() - base[k].double()).flatten()
        padded = torch.nn.functional.pad(y, (0, -len(y) % 64)).view(-1, 64)
        absolute = padded.abs().amax(1)
        unit = packed["unit." + k]
        assert torch.equal(absolute / 7, unit)
        blocks += len(unit)
        empties += int((absolute == 0).sum())
        error = (x.double() - v.double()).abs().flatten()
        # Exact real bound plus safe conversion to the nearest fp32 value.
        upper = (absolute / 14).repeat_interleave(64)[: len(y)]
        slack = x.double().abs().flatten() * 2**-23 + 2**-149
        assert (error <= upper * (1 + 2**-46) + slack).all()
        limits.append(float(error.max()))
        diffs += float(error.square().sum())
        total += float(y.square().sum())
    assert count == columns + exact and columns and added
    return dict(
        coordinates=count,
        packed=columns,
        exact=exact,
        added=added,
        blocks=blocks,
        zero=empties,
        maximum=max(limits),
        error_l2=diffs**0.5,
        change_l2=total**0.5,
    )


def main(pin):
    t, b = s.begin(
        "pack",
        s.R / "pack.py",
        s.R / "fit.py",
        fit.project.CODE,
        s.path("fit"),
        learning.s.R / "study.py",
        learning.s.R / "learning.py",
        learning.s.W / "reader.json",
        learning.ROOT / "release.json",
        BASE,
        FULL,
    )
    torch.set_num_threads(1)
    trained = s.read("fit", pin)
    assert trained["verified"]
    condition = s.file(trained, fit.WEIGHTS)
    m, v = original()
    assert b[str(BASE)] == v["state"] and b[str(FULL)] == m["state"]
    a = load_file(str(BASE))
    y = load_file(str(FULL))
    data = encode(a, y)
    p = s.W / DATA
    key = c.install(p, lambda f: f.write(save(data)))
    check = load_file(str(c.check(p, key)))
    cert = certify(a, y, check)
    sizes = dict(
        joint=BASE.stat().st_size,
        motion=FULL.stat().st_size,
        network=condition.stat().st_size,
        blocks=p.stat().st_size,
    )
    sizes["increment"] = sizes["blocks"] + sizes["network"]
    sizes["ratio"] = sizes["increment"] / sizes["motion"]
    print("bytes", sizes, "verified", cert, flush=True)
    s.finish(
        "pack",
        t,
        b,
        files={DATA: key},
        fit=pin,
        weights=m,
        joint=v,
        certificate=cert,
        bytes=sizes,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
