"""Store one starting state for both optimization runs."""

from safetensors.torch import load_file, save
import torch
import sys
from research.open_reading import study as old, reader as parent, course
from research.printed_lines.learning import code
from . import study as s
from .study import c

RULE = "56a28f1a9600a66edb505de79c657179b965de9defba8db46a22726d2ada1787"
FILE = "initial.safetensors"


def main(pin):
    assert pin == s.FIT
    t, b = s.begin(
        "initial",
        s.R / "initial.py",
        c.check(old.path("reader"), pin),
        c.check(s.A / "initialization.md", RULE),
        gpu=True,
    )
    base = old.read("reader", pin)
    b.update(base["bindings"])
    board = old.energy.energy()
    doc = old.read("course", base["course"])
    lexicon = c.read(old.file(doc, course.TRIE))
    net, source = parent.initialize(lexicon["lookup"])
    state = code(net)
    inv = net.inventory()
    assert inv == base["inventory"]
    trained = load_file(old.file(base, parent.WEIGHTS))
    difference = int((net.book.codes.cpu() != trained["book.codes"]).sum())
    raw = save({k: x.detach().cpu().contiguous() for k, x in net.state_dict().items()})
    files = {FILE: c.install(s.W / FILE, lambda f: f.write(raw))}
    keys = c.digest(net.book.codes.cpu().numpy().tobytes())
    del net
    fixed = parent.deep(len(lexicon["keys"]))
    fixed.load_state_dict(load_file(s.file(dict(files=files), FILE)), strict=True)
    assert code(fixed) == state
    assert all(torch.isfinite(x).all() for x in fixed.state_dict().values())
    print(state, source["similarity"], difference, flush=True)
    s.finish(
        "initial",
        t,
        b,
        board=board,
        parent=pin,
        source=source,
        files=files,
        initial=state,
        same=state == base["initial"],
        prior=base["initial"],
        inventory=inv,
        code_difference=difference,
        codes=keys,
        seed=old.SEED + 4,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
