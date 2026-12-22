"""Receipt chain for learning optical subjects and returning arbitrary ink."""

from pathlib import Path
import os
from research.visual_dialogue import common as c

SEED = 1200458
A = c.BASE / "visual-quotation"
W = Path.home() / ".cache/equisymbol/visual-quotation"
R = Path("research/visual_quotation")
MODEL = Path("models/glyph-stream/visual-quotation")
S = "1d4ecaf9e7c8ea7ecb7412482080302dfe4cd8a709133b33ceba653e79061364"
METHOD = "a207b4055776d92c75d9dc2c8255a8457dd1cf7cda9d370b2584dac31bd5b3cc"
PROOF = "34db8535f77580121eb3564d74089f349b40b666e4ca8727a961ea1243da500e"
ABC = "9d2e97243a927eb431e55693f13273a113fcd6075293843400389f8eaa634bad"
TRAIN = "44df9284c022d0b7103e01f211edeea7158814e2a422bff3f53cbc02fdb2e693"
GLANCE = "a4f6e2aafcd73fbeaf19e0a7c1c3df9b4df1131b19d9fc30158f057aa9ad92c1"
OLD = "d8c0b6a59268e820751cc6b82db3ee1461ea0b2212f168e635ea2e36c66bbcaa"
BASEGRADE = "77b95b2a5fc260293c27d8f4e9578c12eee447ab52a976af4681def24186e90a"
SUBGRADE = "8989d1d53e6b6fd3751bf78f7a0f50389ad2e748fb5f6672920270f23634f384"
BASEOK = "b8f328bed41ab7647621532e4906a80b5d4f570ef17a778d8ceaad3def3ccec6"
SUBOK = "97d00584aec5ac0f0c0a915ce0eb1187faaa569646780d2174582d4937753b1f"
SHAPES = c.HOME / "visual-focus/shapes.npz"
SELECTOR = c.HOME / "visual-evidence-selection/vision.safetensors"
PINS = {
    str(A / "protocol.md"): S,
    str(A / "method.md"): METHOD,
    str(A / "proof.json"): PROOF,
    str(c.BASE / "visual-library/requests.json"): TRAIN,
    str(c.BASE / "visual-focus/alphabet.json"): ABC,
    str(c.BASE / "visual-evidence-selection/fit.json"): GLANCE,
}
STAGES = (
    "prepare",
    "panel",
    "trial",
    "fit",
    "emit",
    "seal",
    "result",
    "recount",
    "service",
)


def path(k):
    if k not in STAGES:
        raise ValueError(k)
    return A / (k + ".json")


def start(k):
    os.umask(0o077)
    t = c.start()
    if path(k).exists():
        raise FileExistsError(path(k))
    if int(c.cost(t)["memory.max"]) > 16 << 30:
        raise ValueError("Use the 16 GiB ceiling")
    c.verify(PINS)
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    return t


def bind(*more):
    return PINS | c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            c.M / "visual_subject.py",
            c.M / "ink.py",
            c.M / "shape_names.py",
            c.R / "common.py",
            "radial/stream_folio.py",
            "radial/stream_shelf.py",
            *more,
        ]
    )


def read(k, pin):
    if not isinstance(pin, str) or len(pin) != 64:
        raise ValueError("Pass the external digest")
    obj = c.read(path(k), pin)
    if obj["stage"] != k or not PINS.items() <= obj["bindings"].items():
        raise ValueError(k)
    c.verify(obj["bindings"])
    return obj, obj["bindings"] | {str(path(k)): pin}


def end(k, t, b, **kw):
    assert PINS.items() <= b.items()
    c.verify(b)
    cost = c.cost(t)
    h = c.save(path(k), dict(stage=k, bindings=b, cost=cost, **kw))
    print(k, h, round(cost["wall_s"], 3), flush=True)
