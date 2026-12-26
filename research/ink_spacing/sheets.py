"""Verify anonymous display and inverse cuts on all published browser replies."""

from io import BytesIO
import json
from pathlib import Path

from PIL import Image
from radial.stream_folio import png
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink_spacing as render
from research.visual_dialogue import common as c
from research.visible_packets import build

A = c.BASE / "ink-spacing"


def main():
    case = c.read(build.BROWSER, build.DIGEST)["browser"]["cases"]
    assert len(case) == 19
    folder = A / "water"
    folder.mkdir(exist_ok=False)
    sources = {}
    results = {}
    bound = c.pins(
        [
            Path("research/ink_spacing/sheets.py"),
            c.M / "ink_spacing.py",
            "equisymbol/space_glyphs.py",
            "research/visible_packets/build.py",
            A / "protocol.md",
            A / "comparison.md",
            A / "proof.json",
        ]
    )
    for name, row in case.items():
        path = build.SAMPLES / (name + ".eqg")
        packet = build.pinned(path, row["packet_sha256"])
        sources[str(path.relative_to(build.ROOT))] = row["packet_sha256"]
        cells = Carrier.receive(lexicon(), packet).ink
        assert cells.fingerprint == row["hash"]
        choices = {}
        for key in ("grid", "close", "paragraph"):
            sheet, cuts = render.display(
                cells, close=key != "grid", paragraph=key == "paragraph"
            )
            img = png(sheet)
            dims = json.dumps(cuts, separators=(",", ":")).encode("ascii") + b"\n"
            with Image.open(BytesIO(img)) as recovered:
                src = render.checked(recovered, json.loads(dims))
            assert src == cells and Carrier.make(lexicon(), src).payload == packet
            choices[key] = dict(
                size=sheet.size,
                positions=cuts["positions"],
                image=c.digest(img),
                geometry=c.digest(dims),
            )
            if name == "water":
                dest = folder / key
                dest.mkdir()
                (dest / "sheet.png").write_bytes(img)
                (dest / "cuts.json").write_bytes(dims)
        results[name] = dict(
            cells=len(cells),
            drawings=len(row.get("aligned", [])),
            fingerprint=cells.fingerprint,
            layouts=choices,
        )
    totals = {
        k: sum(v["layouts"][k]["positions"] for v in results.values())
        for k in ("grid", "close", "paragraph")
    }
    c.verify(sources | bound)
    report = dict(
        browser=build.DIGEST,
        files=sources,
        bindings=bound,
        results=results,
        positions_if_native=totals,
        marks=sum(r["cells"] for r in results.values()),
        cited=sum(r["drawings"] for r in results.values()),
        roundtrips=3 * len(results),
    )
    print(c.save(A / "recovery.json", report), totals, report["marks"], report["cited"])


if __name__ == "__main__":
    main()
