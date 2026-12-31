"""Two fixed weight-space control states. Each restored bundle uses one reader."""

from copy import deepcopy
import sys
from safetensors.torch import load_file, save
import torch
from equisymbol import responsive_page as model
from research.answer_bridge import learning as base
from research.reading_windows.learning import signature
from . import study as s
from .study import first, c
from .loss import third


def index(state, origin):
    obj = deepcopy(c.read(first.PARENT, first.PIN))
    old = obj["parts"]["state"]
    prev = obj["files"].pop(old)
    obj["files"][str(state)] = dict(sha256=c.sha(state), bytes=state.stat().st_size)
    assert prev["bytes"] == state.stat().st_size
    obj["parts"]["state"] = str(state)
    obj["fit"] = origin
    return obj


def main(pin):
    tick, b = s.begin(
        "weights",
        s.path("preserve"),
        first.path("separate"),
        first.PARENT,
        first.R / "learning.py",
        s.R / "loss.py",
        s.R / "weights.py",
        "equisymbol/responsive_page.py",
    )
    candidate = s.read("preserve", pin)
    before = first.read("read", s.CONTROL)
    fixed = first.read("separate", before["weights"][0])
    assert (
        fixed["plan"] == candidate["plan"] and fixed["initial"] == candidate["initial"]
    )
    parent = base.initial("cpu")
    assert signature(parent) == fixed["initial"]
    parent_state = parent.state_dict()
    check = base.initial("cpu")
    paths = dict(incoming=first.PARENT, separate=first.file(before, "separate.json"))
    digests = dict(incoming=first.PIN, separate=before["files"]["separate.json"])
    files = {}
    signatures = {}
    for arm, doc, where in [("separate", fixed, first), ("preserve", candidate, s)]:
        path = where.file(doc, arm + ".safetensors")
        state = load_file(str(path))
        check.load_state_dict(state, strict=True)
        assert signature(check) == doc["terminal"]
        small = third(parent_state, state)
        name = "third_" + arm
        key = name + ".safetensors"
        files[key] = c.install(s.W / key, lambda f: f.write(save(small)))
        restored = load_file(str(s.file(dict(files=files), key)))
        assert all(torch.equal(restored[k], x) for k, x in small.items())
        for branch, weights in [
            (name, s.W / key),
            *([("preserve", path)] if arm == "preserve" else []),
        ]:
            index_name = branch + ".json"
            paths[branch] = s.W / index_name
            # The model index describes its adaptation source. The independent
            # weights receipt authenticates interpolation and all asset bytes.
            h = c.save(paths[branch], index(weights, c.sha(where.path(arm))))
            digests[branch] = files[index_name] = h
    assert set(paths) == set(s.ARMS)
    for arm in s.ARMS:
        meta, data = model.assets(paths[arm], digests[arm])
        assert meta["trainable"] == 26678215
        check.load_state_dict(load_file(str(data["state"])), strict=True)
        signatures[arm] = signature(check)
    assert len(set(signatures.values())) == len(s.ARMS)
    assert (
        signatures["incoming"] == fixed["initial"]
        and signatures["preserve"] == candidate["terminal"]
        and signatures["separate"] == fixed["terminal"]
    )
    s.finish(
        "weights",
        tick,
        b,
        fit=pin,
        indices={k: str(v) for k, v in paths.items()},
        hashes=digests,
        signatures=signatures,
        files=files,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
