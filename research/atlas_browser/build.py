"""Rebuild portable assets from the signed state. No question data required."""

import sys
from subprocess import run
import torch
from . import export as e, study as study
from .study import s, c, local


def main(pin):
    t, b = study.begin(
        "build",
        study.R / "build.py",
        study.R / "parity.py",
        study.R / "parity.mjs",
        s.M / "reader.json",
        s.M / "reader.safetensors",
        s.path("fit"),
        "docs/forms.html",
        "research/visible_packets/carrier.js",
        "equisymbol/quote_visually.py",
        e.NOTICES / "manifest.json",
    )
    fit = s.read("fit", pin)
    torch.set_num_threads(1)
    run(["bash", str(study.R / "compile.sh")], check=True)
    c.verify(b)
    call = [sys.executable, "-m", "research.atlas_browser.export"]
    run(call + ["--resources", "--fixture"], check=True)
    run([sys.executable, "-m", "research.atlas_browser.parity"], check=True)
    run(call + ["--resources", "--fit", pin], check=True)
    assert all(
        c.sha(e.FIXTURE / p) == c.sha(study.SITE / p)
        for p in local.ASSETS
        if p not in ("eye.bin", "release.json")
    )
    release = c.read(study.SITE / "release.json")
    assert release["fit"] == pin and release["atlas"] == s.atlas.PIN
    for f, h in release["hashes"].items():
        c.check(study.SITE / f, h)
    assert (study.SITE / "eye.bin").read_bytes() == e.weights(
        s.m.Reader.load(s.M, pin=fit["package"]).net
    )
    sizes = {x.name: x.stat().st_size for x in study.SOURCES + study.ASSETS}
    study.finish(
        "build",
        t,
        b | c.pins(study.ASSETS),
        fit=pin,
        sizes=sizes,
        total=sum(sizes.values()),
        total_initial=sum(v for k, v in sizes.items() if k != "notices.txt"),
        atlas=release["atlas"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
