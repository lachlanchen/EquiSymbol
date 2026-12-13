"""Compact reading of the actual rectangles left by the line camera."""

from __future__ import annotations

from pathlib import Path
from safetensors.torch import load_file

from .stream_optical_words import OpticalReader, BASE, PUBLIC, checked, record
from .stream_typebank import Matcher
from .stream_reading_layer import Layer
from .stream_page_reading import Reading, layout, resolve

ASSETS = {
    "alphabet.txt": "a67e4f67d45be272f0edbac49212dbb57aa12137e2c28f58e0ca1260ea83554f",
    "reference.safetensors": "8b4a1c52d305b5b3adf8221d0003d755bd006e3b5adf0cc07e7e6e5202f2e04b",
    "cuts.safetensors": "aab456c3e7323c46d9e256e55449ffa872400340c7f8c67dea77ac0f5a6358d6",
    "eye.safetensors": "12e472308f02e97d92c33046f3c400cbae35c54e593b1276cfe86f2b9949d11e",
}
PIN = "7d0fc21425d2f93b8b239b9eff3c34e628327536a1897093c343d16aeb242bd2"
SELECTION = "7ba0ef5ef42d4352d7c090b69348149371024088da72670480d01dc2fabe7dd3"
RESULT = "ef3c7ed310ffbda6e3945dca460b2916104c0c7cba75adc2610eea6a4154cb99"


def restore(pin=PIN, *, device="cpu", root=BASE):
    root = Path(root).resolve()
    folder = root / PUBLIC / "crops"
    if pin != PIN:
        raise ValueError("Use the evaluated compact reader")
    seal = record(folder / "verification.json", SELECTION)
    result = record(folder / "result.json", RESULT)
    if seal["result"] != RESULT or result["decision"]["permitted"] != "cuts":
        raise ValueError("Unverified compact reader")
    fit = record(folder / "cuts-fit.json", pin)
    if fit["arm"] != "cuts":
        raise ValueError("Mismatched observation channel")
    prefix = root / "models/glyph-stream/reading/cuts"
    files = {k: checked(prefix / k, p) for k, p in ASSETS.items()}
    if fit["weights"] != ASSETS["cuts.safetensors"]:
        raise ValueError("The fitted weights do not match this publication")
    descriptors = load_file(str(files["reference.safetensors"]))["keys"].float().to(device)
    letters = files["alphabet.txt"].read_text(encoding="utf-8")
    camera = Matcher.restore(files["eye.safetensors"], ASSETS["eye.safetensors"]).net
    layer = Layer(len(letters), "field")
    layer.load_state_dict(load_file(str(files["cuts.safetensors"])), strict=True)
    base = OpticalReader(
        camera.eval().requires_grad_(False).to(device),
        descriptors,
        letters,
        layer.eval().requires_grad_(False).to(device),
    )
    base.label = "cuts"
    return base


def from_estimates(model, page, estimates, threshold=0.0):
    """Preserve camera segmentation and layout decisions, change only letters.

    The marker between lines is synthetic. Its interpretation is fixed by the
    learned layout, even when a learned visual character is unavailable.
    """
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("Use a confidence in [0, 1]")
    if estimates.original.fingerprint != page.fingerprint:
        raise ValueError("Use estimates for the same original rectangles")
    earlier = resolve(model, page, "learned")
    candidate = tuple(
        c if p >= threshold else None
        for p, c in zip(estimates.probability, estimates.letters, strict=True)
    )
    breaks = {b.at for b in earlier.plan.breaks}
    if any(page.cells[k].box is not None or page.cells[k].method != "layout" for k in breaks):
        raise ValueError("Layout changes require a synthetic separator")
    text = "".join(layout.UNKNOWN if c is None else c for c in candidate)
    mapping = earlier.plan.apply("learned", values=text)
    letters = tuple(
        c if k in breaks or candidate[k] is not None else None
        for k, c in zip(mapping.positions, mapping.value, strict=True)
    )
    return Reading(page, candidate, earlier.plan, letters, mapping, "learned")
