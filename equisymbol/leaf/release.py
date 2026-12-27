"""Verify the measured deployment on the way to its two safetensor files."""

from pathlib import Path
from equisymbol.quotes import ROOT, WEIGHTS, verified

AUDIT = "8a7491b0907ed9118fcc777c8bf5f71fbadc3d1e51b8f35b371a019b5273cb5e"
FAST = "2562a97bb2dc2ce67955d121f32480f87a4bf62c9d764e8997d6d249984b7ab6"


def endpoints(state_dir, study):
    def record(key, pin):
        return verified("united-reading", key, pin)

    audit = record("recount", AUDIT)
    outcome = record("result", audit["result"])
    if not audit["verified"] or audit["answers"] != 42642:
        raise ValueError("Incomplete reproduction")
    evidence = record("seal", outcome["seal"])
    predictions = record("write", evidence["write"])
    learned = record("transfer", predictions["transfer"])
    optical = verified(
        "ink-span",
        "scan",
        verified("whole-intervals", "course", predictions["roster"]["course"][0])[
            "scan"
        ],
    )
    if not (
        outcome["passed"] == outcome["gates"]["transfer"]
        and learned["total"] == outcome["total"] == 85836590
        and learned["steps"] == 18726
        and predictions["responses"] == evidence["checked"] == audit["answers"]
    ):
        raise ValueError("Inconsistent releases")
    if not outcome["passed"] and not study:
        raise ValueError(
            "This state missed the registered qualification. Use --study to inspect."
        )
    spec = dict(
        name="Transfer",
        eye=optical["state"],
        reader=learned["state"],
        coefficients=learned["total"],
        decision=audit["result"],
        audit=AUDIT,
        qualified=outcome["passed"],
        execution="ordinary",
    )
    camera = ROOT / "models/glyph-stream/ink-span/eye.safetensors"
    language = Path(state_dir or WEIGHTS) / "united-reading" / "transfer.safetensors"
    if not camera.is_file() or not language.is_file():
        raise ValueError("This reader uses a local checkpoint. See docs/leaf.md.")
    return spec, camera, language


def executor(model, spec, which):
    if which == "ordinary":
        return None
    if (
        which not in ("direct", "recheck")
        or model.language.marker.device.type != "cuda"
    ):
        raise ValueError("Optional search paths require a CUDA model")
    report = verified("rapid-reading", "result", FAST)
    calibration = verified("rapid-reading", "calibration", report["calibration"])
    branch = report["states"]["transfer"]
    if (
        report["recount"] != AUDIT
        or calibration["states"]["transfer"] != spec["reader"]
    ):
        raise ValueError("Measured a different model")
    if not branch["table"][which]["optional"]:
        raise ValueError("This path did not qualify on all required pages")
    from equisymbol.rapid_reading import Direct, Recheck

    spec.update(execution=which, timing=FAST)
    if which == "direct":
        return Direct(model)
    return Recheck(model, branch["threshold"])
