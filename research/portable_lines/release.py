"""Package the checked coefficients and publish reproducible interface checks."""

import json
from base64 import b64decode
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import subprocess
import sys
from io import BytesIO

from PIL import Image

from equisymbol.portable_lines import export
from . import study as s, driver
from .study import c


def fixtures(root):
    name = root / "kernels.cjs"
    name.write_text(
        export.worker().split("workerSession();")[0] + (s.R / "fixture.cjs").read_text()
    )
    (root / "module.wasm").write_bytes(export.compile_wasm())
    rows = json.loads(subprocess.check_output(["node", str(name), str(root)]))
    assert len(rows["records"]) == 2
    for rec in rows["records"]:
        assert all(v == [0, 0, 0] for v in rec["check"])
        for k in ("typed", "printed"):
            r = rec[k]
            assert r["position"] and r["text"] == r["expected"] and r["geometry"] == 0
            assert abs(r["probability"] - r["reference"]) < 0.01
    return rows


def png(entry):
    image = Image.frombytes(
        "RGBA", (entry["width"], entry["height"]), b64decode(entry["rgba"])
    )
    f = BytesIO()
    image.save(f, format="PNG")
    return f.getvalue()


def interface(file, examples, destination):
    tests = {}
    archive = {}

    def capture(key, record, outputs):
        assert record["kind"] in ("bank", "quote"), record["error"]
        tests[key] = record | dict(
            files={a: c.digest(data) for a, data in outputs.items()}
        )
        archive[key] = outputs

    for k, side in enumerate(["wide", "phone"]):
        viewport = [dict(width=1260, height=830), dict(width=377, height=818)][k]
        with driver.open_file(file, viewport) as (page, info):
            row = examples[k]
            if k == 0:
                page.screenshot(path=destination / "empty.png", full_page=True)
            for style in ("typed", "printed", "mixed", "ink", "rescanned"):
                a, b = [("text", w) for w in row["text"]]
                if style in {"printed", "mixed"}:
                    a = ("image", png(row["images"][0]))
                if style == "printed":
                    b = ("image", png(row["images"][1]))
                if style in {"ink", "rescanned"}:
                    a = (
                        "eqg",
                        archive[side + "-printed"][
                            "eqg" if style == "ink" else "source"
                        ],
                    )
                rec, data = driver.operate(page, a, b)
                key = side + "-" + style
                capture(key, rec, data)
                if style in {"typed", "printed"}:
                    assert rec["text"] == row[style]["text"], key
                    page.screenshot(path=destination / (key + ".png"), full_page=True)
                if style == "rescanned":
                    assert (
                        page.locator("#transcript").text_content()
                        == row["printed"]["text"]
                    )
            # Try a damaged answer immediately after a real one.
            raw = bytearray(archive[side + "-typed"]["eqg"])
            raw[72] ^= 1
            rec, data = driver.operate(
                page, ("eqg", bytes(raw)), ("text", row["text"][1])
            )
            assert rec["kind"] == "error" and not data
            assert (
                page.locator("#reply").is_hidden()
                and page.locator("#answer").text_content() == ""
            )
            tests[side + "-broken"] = rec
            tests[side + "-process"] = info
    # Open the visual file with the original, independent Python codec.
    from equisymbol.visible_reply import Carrier
    from radial.ilm.tokens import lexicon

    for key, items in archive.items():
        r = tests[key]
        out = Carrier.receive(lexicon(), items["eqg"])
        assert not out.corrections and "".join(out.characters) == r["text"]
        if "source" in items:
            src = Carrier.receive(lexicon(), items["source"])
            assert not src.corrections and len(src.ink) == len(out.ink)
            if "printed" in key:
                m = examples[int(key.startswith("phone"))]["images"][0]
                original = Image.open(BytesIO(png(m)))
                for g, pos in zip(src.ink.cells, r["meta"]["cuts"], strict=True):
                    assert original.crop(tuple(pos[:4])).tobytes() == g.rgba
    return tests


def run():
    t = s.open_stage()
    bindings = s.sources()
    s.W.mkdir(exist_ok=True, parents=True)
    assert not s.HTML.exists()
    dest = s.W / "ui"
    dest.mkdir()
    with TemporaryDirectory(dir=s.W) as space:
        root = Path(space)
        subprocess.run(
            [sys.executable, "-m", "research.portable_lines.sample", str(root)],
            check=True,
        )
        rows = fixtures(root)
        spec = (root / "model.json").read_text()
        old = c.sha(root / "weights")
        package = export.assemble(
            root / "Lines.html", manifest=spec, weights=(root / "weights").read_bytes()
        )
        assert (
            old == package["weights"]
            and c.sha(root / "Lines.html") == package["sha256"]
        )
        assert package["bytes"] < 90 << 20
        checks = interface(
            root / "Lines.html", json.loads((root / "fixtures.json").read_text()), dest
        )
        os.link(root / "Lines.html", s.HTML)
    metadata = json.loads(spec)
    s.release(
        "release",
        t,
        bindings,
        package=package,
        kernels=rows,
        interface=checks,
        screenshots={p.name: c.sha(p) for p in dest.glob("*.png")},
        parameters_bytes=metadata["parametersRAM"],
        line=metadata["line"],
        reader=metadata["reader"],
        known_cache_misses=metadata["cacheMisses"],
        verified=True,
    )


if __name__ == "__main__":
    run()
