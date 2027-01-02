"""List what is required for a private installation. Never copy a training tree.

Run this module from a new interpreter, without -O. Every selected non-code
asset is named explicitly, even when imports read extra files incidentally.
"""

from __future__ import annotations

from pathlib import Path
import sys
import os
import importlib.util
import json
from importlib.metadata import version
import platform

from tools import glyph_port as kit

ASSETS = {
    "answer-runs/residual.safetensors": "abb42bf93ce039f4f8c1248f97b0b7473f01e5d1ca02a213b2b95ee115622dbd",
    "phrase-ink/residual.safetensors": "67a89c936b9744458a513e76560cfd361ea9bd571eed28ee2c7459709e0fcf04",
    "letter-parts/parts.safetensors": "03a19eaf6cbd25a813aa49d3f8932b0a950d80393b2a5d045bc51d801edda65b",
    "open-quote/shared.safetensors": "0c3a79ec23cffb3084adac966a38540cf54483ada5503938132499cd5558f198",
    "ink-pressure/pressure.safetensors": "bedf2164188e1443a41d189e93a9dccb14f787ccd791d6e7be2957d81a708371",
    "paired-type/grid.json": "84867a53064acd6a27704a5a2a05192cd351c849eec5ab8f9d0fe535bf17f775",
    "two-sided-ink/dense.safetensors": "637c30b4c6e3b093c61f471c1d8ee52b1bc6afdcfcb1742a7f7ac615bd8215e9",
    "handwriting/character/export/reader.json": "3e9d76aff465c4a960e052949e051d0add7f684a2fc406d070f62ceb293e2ace",
    "handwriting/character/export/encoder.safetensors": "0521355677b28da43d6fdd6b847a9b78376b493bc9f357249adf209c90023647",
    "handwriting/character/export/names.json": "fd6eb2293c9627360ca88953c03b8325b392e4201cf7bfd6395612b9451e953a",
    "local-glance/strength.json": "588b71245096fa893b3cd934acfd27cbda4304a558442083b46589099642a639",
    "phrase-ink/alphabet.json": "5f9e1fa7f75ff51265fade8bacd8d2f2bf41f5f951cda69fee0531ce6d73f8c3",
    "ink-translation/visual-runs.json": "0f96449fc0885049645d40292d783728942a3c155683ef510b4cf0b5c120aa92",
}
EXTRA = """
tools/glyph_port.py
equisymbol/studio_ink/ui/index.html
equisymbol/studio_ink/ui/studio.js
equisymbol/studio_ink/ui/studio.css
equisymbol/open_reading/local.cjs
equisymbol/open_reading/MiniLM-NOTICE.txt
equisymbol/open_reading/ORIGINS.txt
models/glyph-stream/tiles/fonts-hanazono.LICENSE.txt
models/glyph-stream/tiles/fonts-noto-cjk.LICENSE.txt
models/glyph-stream/tiles/manifest.json
models/glyph-stream/tiles/palette.bin
models/glyph-stream/bytes.json
docs/read-5fd06c127744aed7.eqm
docs/read-page.html
evidence/stream-v1/phrase-ink/choice.json
evidence/stream-v1/open-reading/site.json
evidence/stream-v1/coherent-reading/browser.json
evidence/stream-v1/coherent-reading/site.json
evidence/stream-v1/coherent-reading/export.json
evidence/stream-v1/pictured-reading/examples/columns.png
""".split()
safe = ("equisymbol/", "radial/", "tools/", "research/")


def imports():
    root = kit.ROOT
    seen = set()

    def tracker(event, args):
        if event != "open" or not isinstance(args[0], str):
            return
        q = Path(os.path.abspath(args[0]))
        if not q.is_relative_to(root):
            return
        if q.parent.name == "__pycache__":
            try:
                q = Path(importlib.util.source_from_cache(str(q)))
            except ValueError:
                return
        n = q.relative_to(root).as_posix()
        if n.startswith(safe) and q.suffix in (".py", ".js", ".cjs") and q.is_file():
            seen.add(n)

    sys.addaudithook(tracker)
    from equisymbol.studio_ink import cli, server, desk, assets, quote, strip, typeset
    from equisymbol.coherent_reading import reader, installation
    from equisymbol.unified_ink import optics
    from equisymbol.phrase_ink import restore, runtime
    from equisymbol.letter_parts import desk as letters, camera, release
    from equisymbol.full_script import alphabet as full
    from equisymbol.answer_runs import release as active
    from equisymbol.day import styles, glance, surrounding
    from equisymbol import local_glance, paired_capture, side_predictor
    from research.vision_paths import gpu_lock
    from radial.ilm.tokens import vocabulary, lexicon

    assert all(
        (
            cli,
            server,
            desk,
            assets,
            quote,
            strip,
            typeset,
            reader,
            optics,
            restore,
            runtime,
            letters,
            camera,
            release,
            full,
            styles,
            glance,
            surrounding,
            local_glance,
            paired_capture,
            side_predictor,
            gpu_lock,
            active,
        )
    )
    installation.installed()
    vocabulary()
    lexicon()
    return {x for x in seen if not x.startswith("research/studio_port/")}


def collect():
    files = imports()
    from equisymbol.phrase_ink import alphabet as a, restore
    from equisymbol.studio_ink import typeset
    from tools import read_glyphs

    files.update(EXTRA)
    assert read_glyphs.RELEASE.resolve().relative_to(kit.ROOT).as_posix() in files
    assert len(files) > 100
    result = {n: kit.identify(kit.item(kit.ROOT, n)) for n in sorted(files)}
    for name, h in ASSETS.items():
        n = ".local/stream-v1/" + name
        v = kit.identify(kit.item(kit.ROOT, n))
        if v[1] != h:
            raise ValueError("Unexpected weight or table: " + name)
        result[n] = v
    fonts = {}
    for n, i, sha in typeset.FACES:
        size, h = kit.identify(typeset.ROOT / n)
        if h != sha:
            raise ValueError(n)
        fonts[n] = [size, h]
    base = {
        k: [(a.DIRECTORY / k).stat().st_size, h]
        for k, h in dict(
            restore.WEIGHTS,
            **{
                "config.json": a.CONFIG,
                "model.safetensors.index.json": a.INDEX,
                "tokenizer.json": a.TOKEN,
            },
        ).items()
    }
    # A serving-time check rehashes the original sharded base, including all
    # external tensors. No snapshots or training software go in this tree.
    return dict(
        format=kit.VERSION,
        base=base,
        revision=a.REVISION,
        fonts=fonts,
        files=result,
        tested={
            "python": platform.python_version(),
            **{
                k: version(k)
                for k in (
                    "numpy",
                    "torch",
                    "safetensors",
                    "tokenizers",
                    "fonttools",
                    "pillow",
                    "scipy",
                )
            },
        },
    )


def main():
    if not __debug__ or not sys.dont_write_bytecode or sys.argv[1:]:
        raise ValueError("Run with python -B -m research.studio_port.build")
    version = collect()
    path = kit.ROOT / kit.MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(version, indent=2, sort_keys=True) + "\n").encode()
    if not path.exists():
        with path.open("xb") as file:
            file.write(data)
    if path.read_bytes() != data:
        raise ValueError("Unexpected inventory changes")
    print(kit.verify(external=False))


if __name__ == "__main__":
    main()
