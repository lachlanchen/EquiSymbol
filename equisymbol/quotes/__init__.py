"""Local quotation desk. Both reader choices consume pixels and return original ink."""

import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence/stream-v1"
WEIGHTS = ROOT / ".local/stream-v1"
PINS = {"whole": "fac0c6b6b59161e4b3b20ab7e10f84b65b98f65a1e02c8148e828125a8d1df3f", "empty": "3d20c7b65c061c9859442d41338b86aa442883b2a5b6cae4ebeae2a387fb2af7"}


def verified(folder, key, pin):
    path = EVIDENCE / folder / (key + ".json")
    if not pin or not path.is_file():
        raise ValueError("No verified release in " + folder)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Changed record " + str(path))
    value = json.loads(raw)
    if value.get("stage") != key:
        raise ValueError("Unexpected stage " + key)
    return value


def provenance(reader, study=False):
    """Check the final audit, decision, training and shared scanner receipts."""
    folder = {"whole": "whole-intervals", "empty": "empty-interval"}[reader]

    def get(key, pin):
        return verified(folder, key, pin)

    proof = get("recount", PINS[reader])
    report = get("result", proof["result"])
    if not proof["matched"] or report["qualified"] != proof["qualified"]:
        raise ValueError("Unverified measurements")
    if not report["qualified"] and not study:
        raise ValueError(
            "Reader did not qualify. For research explicitly pass --study."
        )
    seal = get("closed", report["closed"])
    record = get("vision", seal["vision"])
    if not seal["closed"]:
        raise ValueError("Incomplete evaluation")
    threshold = None
    if reader == "empty":
        policy = get("thresholds", record["policy"])
        fit = get("fit", record["fit"])
        if not (
            policy["fit"] == report["fit"] == record["fit"]
            and policy["state"] == fit["state"]
            and policy["thresholds"] == proof["thresholds"] == record["thresholds"]
        ):
            raise ValueError("Changed abstention policy")
        threshold = proof["thresholds"]["empty"]
    else:
        fit = get("whole", record["whole"])
    course = get("course", fit["course"])
    scanner = verified("ink-span", "scan", course["scan"])
    return dict(
        reader=reader,
        folder=folder,
        coefficients=fit["total"],
        visual=scanner["state"],
        context=fit["state"],
        experimental=not report["qualified"],
        threshold=threshold,
        decision=proof["result"],
        audit=PINS[reader],
    )


def restore(reader, device="cpu", *, study=False, state_dir=WEIGHTS):
    spec = provenance(reader, study)
    camera = ROOT / "models/glyph-stream/ink-span/eye.safetensors"
    weight = (
        Path(state_dir)
        / spec["folder"]
        / ("fit.safetensors" if reader == "empty" else "whole.safetensors")
    )
    if not camera.is_file() or not weight.is_file():
        raise ValueError(
            "Local checkpoint required. Follow docs/quotation-reader.md for the training files."
        )
    from equisymbol.ink_span.answer import Model

    model = Model.restore(camera, spec["visual"], weight, spec["context"], device)
    if reader == "empty":
        from equisymbol.empty_interval import Reader

        model = Reader(model, "empty", spec["threshold"])
    return model, spec
