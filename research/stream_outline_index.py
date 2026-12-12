"""Compile a compact pixel index without bundling fonts or input documents."""

from collections import Counter
import os
from pathlib import Path
import time
import unicodedata
from fontTools.ttLib import TTFont
import numpy as np

from radial.stream_outlines import engine, fingerprint, open_font, paint, FORMAT, PREFIX, ITEM
from research.stream_legend import EVIDENCE, ASSETS, sha, write

REPORT = EVIDENCE / "impressions"
PLAN = "9311981a8371996116fb15af4fbe73c92cf39de663185a50fa31c3f68d77ab68"
PUB = ASSETS / "impressions"
INDEX = PUB / "outline.idx"
MANIFEST = PUB / "manifest.json"
CJK = "opentype/noto/NotoSansCJK-Regular.ttc"
HAN = ["truetype/hanazono/HanaMin" + k + ".ttf" for k in ("A", "B")]
NAMES = """Cuneiform EgyptianHieroglyphs AnatolianHieroglyphs Phoenician OldPersian
OldTurkic LinearA LinearB Meroitic Cypriot Carian Ugaritic MayanNumerals
OldItalic Lycian OldHungarian OldPermic Gothic Runic Nushu ImperialAramaic
Avestan Lydian Sogdian Brahmi OldSogdian InscriptionalPahlavi PsalterPahlavi
OldNorthArabian OldSouthArabian Miao Tifinagh Glagolitic Ogham Bamum Coptic
Kharoshthi Mandaic Vai Deseret Elbasan Osmanya PahawhHmong Mro Symbols Symbols2"""
FACES = (
    [(CJK, 3)]
    + [("truetype/noto/NotoSans" + k + "-Regular.ttf", 0) for k in NAMES.split()]
    + [
        ("truetype/noto/NotoSerifTangut-Regular.ttf", 0),
        *[(p, 0) for p in HAN],
        ("truetype/noto/NotoSans-Regular.ttf", 0),
        ("truetype/dejavu/DejaVuSans.ttf", 0),
    ]
)


def resources():
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[-1].strip().strip(
        "/"
    )
    q, p = map(int, (root / "cpu.max").read_text().split())
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert (
        int((root / "memory.max").read_text()) <= 3 * 2**30
        and int((root / "memory.swap.max").read_text()) == 0
        and q <= p
    )
    return root


def costs(r, start):
    return dict(
        wall=time.perf_counter() - start,
        cpu=time.process_time(),
        cpu_limit=1,
        peak=int((r / "memory.peak").read_text()),
        swap_peak=int((r / "memory.swap.peak").read_text()),
    )


def printable(u):
    return unicodedata.category(chr(u))[0] in "LNPS"


def main():
    rs = resources()
    start = time.perf_counter()
    if sha(REPORT / "plan.md") != PLAN or MANIFEST.exists():
        raise ValueError("Wrong stage")
    occupied = set()
    rows = []
    faces = []
    for number, (path, index) in enumerate(FACES):
        font = PREFIX / path
        face = open_font(font, index)
        with TTFont(font, fontNumber=index, lazy=True) as src:
            coded = src.getBestCmap()
            available = {u for u, name in coded.items() if name != ".notdef" and printable(u)}
        accepted = 0
        empty = 0
        replacement = paint(face, chr(0x10FFFF))
        for u in sorted(available - occupied):
            g = paint(face, chr(u))
            if not g or g == replacement:
                empty += 1
                continue
            occupied.add(u)
            rows.append((u, number, fingerprint(g.rgba)))
            accepted += 1
        faces.append(
            dict(
                path=path,
                face=index,
                name=face.getname(),
                sha=sha(font),
                bytes=font.stat().st_size,
                assigned=accepted,
                empty=empty,
            )
        )
        if accepted > 200:
            print(
                "indexed",
                number,
                face.getname(),
                accepted,
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    keys = Counter(d for _, _, d in rows)
    PUB.mkdir(parents=True, exist_ok=True)
    raw = np.array(sorted(rows), dtype=ITEM).tobytes()
    if len(raw) > 3 * 2**20:
        raise ValueError("storage")
    INDEX.write_bytes(raw)
    write(
        MANIFEST,
        dict(
            format=FORMAT,
            engine=engine(),
            unicode=unicodedata.unidata_version,
            faces=faces,
            plan=PLAN,
            code=sha("radial/stream_outlines.py"),
            builder=sha(__file__),
            digest=sha(INDEX),
            bytes=len(raw),
            distinct_prefixes=len(keys),
            unique_prefixes=sum(i == 1 for i in keys.values()),
            scalars=len(rows),
            external_bytes=sum(d["bytes"] for d in faces),
        ),
    )
    assert len(raw) + MANIFEST.stat().st_size <= 3 * 2**20
    write(REPORT / "build.json", dict(manifest=sha(MANIFEST), **costs(rs, start)))
    print("complete", sha(MANIFEST), len(keys), len(rows), len(raw))


if __name__ == "__main__":
    main()
