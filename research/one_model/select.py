"""Read original experiment decisions. A single choice applies to every request."""

from .pack import File, Sources, m, Path
import json

P = Path("evidence/stream-v1")
L = Path(".local/stream-v1")
RULE = "ce82093b0f0c8f850ae8652caf5ba4a23054380a23ab4298b8af58983f2ae35d"
PUBLIC = P / "one-model"
PRIVATE = L / "one-model"
STUDENT = "page-encoder/writing/glyph-law/student"
BASE = {
    "glyph-context/shared.json": "c10c4639ba5bd2f03910b8a90ada2e2f0c7f6e8955cee298536d3d149923f332",
    STUDENT + "/guided/fit.json": "6df39cc1c5975fd23abfa0713072d0d3386070d6f596e6521f4d3c485a827b25",
    "visual-features/joint.json": "7195e137ec6f362e9986b5a1c9b36fa952a347bdbcafb23d070ca6689b478d50",
    "visual-language/optical.json": "b9e41116832f4373e2ec4f7ae75f746aa997f830d2d82d540b14e0f1ffa27d16",
}


def require(flag):
    if not isinstance(flag, bool):
        raise ValueError("Use an explicit decision")
    return flag


def choose(delivery, continuation, drawing, context=None, folded=None):
    camera = delivery["default_camera"]
    spans = continuation["preferred"] if camera == "joint" else "original"
    route = drawing["preferred"]
    if route == "pretrain":
        if any(drawing["eligible"].values()):
            raise ValueError("Inconsistent fallback")
        route = "shared"
    elif not require(drawing["eligible"][route]):
        raise ValueError("Drawing route did not qualify")
    pen = "guided"
    if context is not None:
        if require(context["eligible"]) != all(require(v) for v in context["checks"].values()):
            raise ValueError("Inconsistent context judgment")
        if context["eligible"] and require(context["transfer"]):
            pen = "context"
    if folded is not None:
        if context is None:
            raise ValueError("Missing preceding decision")
        if require(folded["passes"]) != all(require(v) for v in folded["improvement"].values()):
            raise ValueError("Inconsistent folded judgment")
        if folded["passes"] and pen == "context":
            pen = "folded"
    return m.Configuration(camera, spans, route, pen, require(delivery["reuse"][camera]))


def resolve(pins):
    """Use independently supplied digests for both selected weights and predecessor decisions."""
    m.checked(PUBLIC / "protocol.md", RULE)
    evidence = dict(pins)
    if any(k in evidence and evidence[k] != pin for k, pin in BASE.items()):
        raise ValueError("Changed baseline")
    evidence.update(BASE)

    def load(key):
        return json.loads(m.checked(P / key, evidence[key]))

    delivery = load("visual-language/reuse.json")
    if delivery["baseline"] != evidence["visual-reading/result.json"]:
        raise ValueError("Different base measurements")
    if (
        "joint" if require(load("visual-reading/result.json")["decision"]["robustness"]) else "local"
    ) != delivery["delivery"]["default_camera"]:
        raise ValueError("Camera does not match the robustness decision")
    continuation = load("reading-transfer/result.json")["decision"]
    draw = load("drawing-again/result.json")["decision"]
    ckey, fkey = "context-writing/decision.json", "folded-writing/decision.json"
    cfg = choose(
        delivery["delivery"],
        continuation,
        draw,
        load(ckey)["decision"] if ckey in evidence else None,
        load(fkey)["decision"] if fkey in evidence else None,
    )
    shared = File(
        L / "glyph-context/shared/weights.safetensors", load("glyph-context/shared.json")["weights"]
    )
    reader = shared
    if cfg.spans != "original":
        doc = load("reading-transfer/" + cfg.spans + ".json")
        if doc["origin"] != shared.pin:
            raise ValueError("Reader has a different training origin")
        reader = File(L / "reading-transfer" / cfg.spans / "weights.safetensors", doc["weights"])
    canvas = None
    if cfg.drawing != "shared":
        doc = load("drawing-again/" + cfg.drawing + ".json")
        if doc["bindings"]["parent_weights"] != shared.pin or doc["route"] != cfg.drawing:
            raise ValueError("Drawing branch from another parent")
        canvas = File(L / "drawing-again" / (cfg.drawing + ".safetensors"), doc["weights"])
    route, report = {
        "guided": (STUDENT + "/guided", STUDENT + "/guided"),
        "context": ("context-writing/context", "context-writing/context"),
        "folded": ("folded-writing/trained", "folded-writing"),
    }[cfg.pen]
    writer = File(L / route / "writer.safetensors", load(report + "/fit.json")["weights"])
    joint = load("visual-features/joint.json")
    camera = (
        File(P / "visual-features/joint.safetensors", joint["weights"])
        if cfg.scanner == "joint"
        else File(*m.PREDICT)
    )
    cache = (
        File(L / "visual-language/optical.bin", load("visual-language/optical.json")["table"])
        if cfg.reuse
        else None
    )
    return cfg, Sources(shared, reader, writer, camera, canvas, cache)
