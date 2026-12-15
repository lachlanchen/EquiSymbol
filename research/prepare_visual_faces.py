"""Compile an anonymous exact print relation before opening the question files."""

import json
import sys
from time import perf_counter
from radial import form_ink as ink
from radial.form_archive import prints
from radial.visual_faces import Faces
from radial.form_material import BASE, ROOT, sha, read
from radial.build_chronicle import DEFAULT
from radial.trace_forms import KEY

PLAN = "1d1af532cbfc89f8204f852dabc81b4f5f563c5b71e16f410eb6941a0df7cb44"
BOUND = "fbf33d61ac7f40ef6f76832f2a831b90d444bc8050e862fea2347d75aed4c064"
HTML = "cdf871d2012fce349801baa7f14425f08e38c70da01c0ccb8566f30a585da8ed"
NATIVE = "e6b32da041e8e6df0756b2bee53f5bd47bef0f0fdcdf630176c06501df3d42de"
SCORE = "53f39a43fec2ff18974ea809857ae2d9cab63dff818be8da288d816ae6e3732d"
FIT = "8e27e403ffd06e36f9721b530e33263c2cc4ab5b1fbe734435478159d6536bff"
OUT = BASE / "faces"
PACK = ROOT / "models/chronicle/faces/ink.gz"


def save(file, item):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("xb") as f:
        f.write(
            (
                json.dumps(item, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode()
        )
    print(file.name, sha(file.read_bytes()), flush=True)


def main():
    if sys.flags.optimize:
        raise RuntimeError("Enable checks")
    t = perf_counter()
    read(OUT / "design.md", PLAN)
    m = json.loads(read(BASE / "reader/bindings.json", BOUND))
    raw = read(DEFAULT, HTML)
    doc = json.loads(raw.split(KEY, 1)[1].split(b"</script>", 1)[0])
    if doc["pins"] != m or doc["preview"] or len(doc["font"]["chars"]) != 28599:
        raise ValueError("Need the published expanded alphabet")
    del raw
    first = prints(doc["font"])

    def other():
        for c in first:
            try:
                yield ink.print_cell(c, 1)
            except ValueError:
                yield None

    r = perf_counter()
    blob, result = Faces.compile(first.values(), other())
    elapsed = perf_counter() - r
    result.update(
        protocol=PLAN,
        bindings=BOUND,
        edition=HTML,
        print_bank=doc["font"]["tiles"]["sha"],
        fonts={n: sha(ink.load_font(n)[2].read_bytes()) for n in (*ink.FACE, *ink.FALLBACK)},
        code={
            f: sha((ROOT / f).read_bytes())
            for f in (
                "radial/form_ink.py",
                "radial/form_archive.py",
                "radial/visual_faces.py",
                "research/prepare_visual_faces.py",
            )
        },
        compile_s=elapsed,
        total_s=perf_counter() - t,
    )
    print(result, flush=True)
    PACK.parent.mkdir(exist_ok=True, parents=True)
    with PACK.open("xb") as f:
        f.write(blob)
    save(OUT / "preparation.json", result)


if __name__ == "__main__":
    main()
