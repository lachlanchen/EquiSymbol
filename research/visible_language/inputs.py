"""Training provenance and shared assets. No scoring releases are opened."""

from pathlib import Path
from safetensors.torch import load_file
from equisymbol.evidence_reader import EvidenceReader
from research.evidence_geometry import train as old, release as parent
from research.visual_phrases import initialize as init, release as original, train as earlier
from research.question_change import paths as d
from research.train_stream_glance import signature
from .learning import ARMS as ARMS

ROOT = Path("research/visible_language/")
PUBLIC = Path("evidence/stream-v1/visible-language/")
PRIVATE = Path(".local/stream-v1/visible-language/")
DESIGN = "2b919f2969b7540977d207075f0b15a18445da5885a786cfe8690094e900fa10"
ORIGINAL = "e6cae33ad54cf7efcd3b33b104993a0d1ac26dfa4da30e8baacf7d4314e58314"
REFERENCE = "6ac8eee95583e7e9bed4046f76358b231d8cef51efc96d9eec61f7b7ff3e2bce"


def binding(rule):
    if rule != DESIGN or not __debug__:
        raise ValueError("A signed design with checks enabled is required")
    d.check(PUBLIC / "protocol.md", rule)
    old_models = parent.verify(ORIGINAL)
    reference = old_models["bindings"]["reference"]
    assert reference == REFERENCE
    deep = old_models["bindings"]["training"]["deep"]
    bound = d.read(original.OUT, REFERENCE)["bindings"]["training"]["bound"]
    base, path = earlier.paths("bound")
    trained = d.read(path, bound["fit"])
    assert trained["weights"] == bound["weights"]
    d.check(base / "reader.safetensors", bound["weights"])
    files = sorted(
        set(
            (
                *old.CODE,
                "equisymbol/visible_language.py",
                *(str(ROOT / t) for t in ("train.py", "inputs.py", "learning.py", "test_grid.py")),
            )
        )
    )
    return dict(
        protocol=DESIGN,
        ancestor=ORIGINAL,
        reference=REFERENCE,
        deep=deep["fit"],
        teacher=deep["signature"],
        parent=bound,
        training_binding=old.binding(parent.PLAN, deep["fit"]),
        code={f: d.digest(f) for f in files},
    )


def guard(start):
    cost = init.guard(start)
    if cost["allocated"] > 19 * 2**30:
        raise RuntimeError("Device allocation")
    return cost


def teacher(b, device):
    root, path = old.paths("deep")
    state = d.read(path, b["deep"])
    model = EvidenceReader(d.read(init.OUT, old.START)["size"], depth=12)
    model.load_state_dict(load_file(str(d.check(root / "reader.safetensors", state["weights"]))))
    assert signature(model) == state["final"] == b["teacher"]
    return model.eval().requires_grad_(False).to(device)
