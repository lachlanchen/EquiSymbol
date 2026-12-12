"""Reopen actual browser downloads and verify portable and raster transfers."""

import shutil
from PIL import Image

from radial.stream_codec import StreamCodec
from radial.stream_actions import Alphabet, Spellings
from radial.stream_raster import Tiles
from radial.stream_folio import Folio, Glyph
from radial.stream_tape import Joint
from radial.stream_unframed import Reader
from research.stream_legend import sha, read, write, ASSETS, ROOT
from research.stream_outline_index import REPORT

EVIDENCE = "87049067bffdeac5a850dd3c2535cdfeb50e41f899237666f772a2ffbf1a4ec5"


def verify():
    if sha(REPORT / "transfer.json") != EVIDENCE:
        raise ValueError("error in upstream transport")
    out = REPORT / "desktop.json"
    if out.exists():
        raise FileExistsError(out)
    files = ROOT / "studio"
    reader = Reader.load(
        Joint(Alphabet.native(Spellings(Tiles.load()), StreamCodec.load(ASSETS / "bytes.json")))
    )
    sample = "𒀭 𓁹 𡚾 水 ⽔ A Α А"
    tests = read(files / "desk-forms.json")
    assert len(tests) == 4 and tests[0] == tests[1] and tests[2] == tests[3]
    row = read(files / "ink-row.json")
    assert row["sha"] == sha(files / "ink-row.png")
    with Image.open(files / "ink-row.png") as pic:
        assert Glyph.from_image(pic.crop((64, 0, 128, 64))).digest == row["marker"]
    slices = reader.prepare((files / "ink-row.png").read_bytes())
    assert isinstance(slices, Folio)
    digest = {}
    keep = ["desk-outline-check.png"]
    for i, base in enumerate(["exact-ink", "ink-only", "ink-bound", "ink-mapped"]):
        source = reader.inspect((files / (base + ".png")).read_bytes())
        archive = reader.inspect((files / (base + ".eqg")).read_bytes())
        assert source.archive() == archive.archive()
        if i < 2:
            keep.extend(base + s for s in [".png", ".eqg"])
            assert source.visual.fingerprint == tests[2 * i]["sha256"]
            assert source.archive() == reader.inspect(sample, pure=i == 1, all_letters=i == 1).archive()
            assert source.reading.project() == tests[2 * i]["outlines"]["reading"]
            assert source.reading.fingerprint == tests[2 * i]["outlines"]["letters"]
            assert len(source.projection.ambiguous) == 5 * i
        else:
            assert source.visual.cells[1].digest == row["marker"]
            assert source.reading.project() == "𒀭\ufffc𓁹"
            assert (
                source.visual.fingerprint
                == (slices if i == 2 else reader.inspect(slices).reading).fingerprint
            )
        digest[base] = dict(
            archive=sha(files / (base + ".eqg")),
            png=sha(files / (base + ".png")),
            visual=source.visual.fingerprint,
            objects=len(source.tape.bank),
            ambiguous=len(source.projection.ambiguous),
            reading=source.reading.fingerprint,
            ids=reader.joint.read(source.lexical).addresses,
        )
    for name in keep:
        shutil.copyfile(files / name, REPORT / name)
    write(
        out,
        dict(
            replay=EVIDENCE,
            files=digest,
            row=row,
            downloads={k: sha(REPORT / k) for k in keep},
            source={
                path: sha(path)
                for path in (
                    "radial/stream_unframed.py",
                    "radial/stream_desk.py",
                    "radial/desk/desk.js",
                    "radial/desk/index.html",
                    "radial/desk/desk.css",
                    "tests/test_stream_outlines.py",
                    "research/check_stream_outline_desk.py",
                )
            },
            input=sample,
            roundtrip=tests,
        ),
    )
    print("checked", sha(out))


if __name__ == "__main__":
    verify()
