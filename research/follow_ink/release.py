"""Install only a verified, final visual reader. No downloads or new model execution."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
from .study import E, W, FITS, c

TARGET = Path("models/glyph-stream/follow-ink")


def describe(browser, verified):
    def get(name, digest):
        return c.read(E / (name + ".json"), digest)

    public = get("browser", browser)
    verify = get("verification", verified)
    decision = get("individual-result", public["decision"])
    if verify["individual"] != public["decision"] or not verify["single"]:
        raise ValueError("Missing independent count")
    batch = get("result", verify["result"])
    solo = get("individual", decision["individual"])
    freeze = get("freeze", verify["freeze"])
    arm = public["edition"]
    if arm not in FITS or not decision["passed"] or not public["passed"]:
        raise ValueError("No qualified reader")
    if len(public["rows"]) != 11 or not all(
        r["checks"] and all(r["checks"].values()) for r in public["rows"].values()
    ):
        raise ValueError("Browser evidence incomplete")
    for val in (
        batch["decision"]["eligible"],
        solo["selected"],
        decision["released"],
        public["hardware"]["about"]["page_update"],
    ):
        if val != arm:
            raise ValueError("Different page readers")
    if not verify["freeze"] == batch["freeze"] == solo["freeze"]:
        raise ValueError("Unmatched evaluation sources")
    fit = freeze["weights"][FITS.index(arm)]
    meta = get(arm, fit)
    data = public["hardware"]["about"]
    if (
        meta["arm"] != arm
        or not data["adapter"] == meta["weights"] == solo["weight"]
        or data["components"]["adapter"] != meta["parameters"]
    ):
        raise ValueError("Unknown update or size")
    return dict(
        format="visual-page/1",
        arm=arm,
        reader="reader.safetensors",
        sha256=meta["weights"],
        bytes=meta["bytes"],
        parameters=meta["parameters"],
        source=data["source"],
        revision=data["revision"],
        base=data["base"],
        training=fit,
        sources=verify["sources"],
        evaluation=verify["result"],
        individual=verify["individual"],
        verification=verified,
        browser=browser,
    )


def package(browser, verified):
    info = describe(browser, verified)
    if TARGET.exists():
        raise FileExistsError(TARGET)
    original = c.check(W / (info["arm"] + ".safetensors"), info["sha256"])
    if original.stat().st_size != info["bytes"]:
        raise ValueError("Wrong byte count")
    with TemporaryDirectory(dir=TARGET.parent) as tmp:
        out = Path(tmp) / "release"
        out.mkdir()
        os.link(original, out / info["reader"])
        pin = c.save(out / "fit.json", info)
        c.check(out / info["reader"], info["sha256"])
        out.rename(TARGET)
    print("release", pin)


if __name__ == "__main__":
    package(*sys.argv[1:])
