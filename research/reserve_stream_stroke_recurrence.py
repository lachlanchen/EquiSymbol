"""A different printing of the pinned one-example picture dictionary."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from radial.stream_folio import Folio
from research import stream_external_ink as earlier
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import EVIDENCE, ROOT, FONTROOT, sha, read, write

SOURCE = EVIDENCE / "ancient/recurrent"
LOCAL = ROOT / "ancient/recurrent"
PLAN = "bc487b59794c143f35dd744a4206cb271ce499b7a3edc23e234b152d169bca23"
ORIGINAL = "53044aaf53a235a4d23ec70ccd04a2444f0f3e15ba5c2ae1aeb1645b8650c34e"
LARGE = "aaca07ed7c7d008590ad59228fbf0ba0997d79257bc9079967f8f343f326f331"
FONT = FONTROOT / "opentype/noto/NotoSerifCJK-ExtraLight.ttc"
EXTRA = LOCAL / "light.zip"
GOLD = LOCAL / "light.json"
DATA = SOURCE / "reservation.json"


def pack(page, path):
    with ZipFile(path, "x") as z:
        for i, b in enumerate(page.pages(columns=24, limit=192)):
            z.writestr(ZipInfo(f"{i:05}.png"), b)
    return dict(sha=sha(path), fingerprint=page.fingerprint, cells=len(page), bytes=path.stat().st_size)


def unpack(path, stamp):
    if sha(path) != stamp["sha"]:
        raise ValueError("archive mismatch")
    with ZipFile(path) as z:
        f = Folio.join(z.read(k) for k in z.namelist())
    if (
        f.fingerprint != stamp["fingerprint"]
        or len(f) != stamp["cells"]
        or any(g.text is not None for g in f.cells)
    ):
        raise ValueError("image stream mismatch")
    return f


def survey(candidates, unavailable):
    # Count every collision before excluding previously seen masks.
    freq = Counter(x[1] for x in candidates if x is not None)
    counts = Counter()
    eligible = []
    for i, item in enumerate(candidates):
        if item is None:
            counts["missing"] += 1
        elif item[1] in unavailable:
            counts["prior"] += 1
        elif freq[item[1]] > 1:
            counts["ambiguous"] += 1
        else:
            key = sha256(b"extra-light-hk/" + bytes.fromhex(item[0].digest)).digest()
            eligible.append((key, i, item[0]))
    return sorted(eligible), dict(counts)


def authenticate(reservation):
    if sha(DATA) != reservation:
        raise ValueError("reservation mismatch")
    r = read(DATA)
    if (
        sha(SOURCE / "design.md") != r["design"]
        or r["design"] != PLAN
        or r["source"] != sha(__file__)
        or r["original"] != ORIGINAL
        or sha(earlier.SOURCE) != ORIGINAL
        or r["optical"] != earlier.OLD
        or sha(Path(earlier.__file__)) != read(earlier.SOURCE)["source"]
    ):
        raise ValueError("stale inputs")
    return r


def inputs(reservation):
    r = authenticate(reservation)
    bank, probe = earlier.inputs(ORIGINAL)
    return bank, dict(original=probe, light=unpack(EXTRA, r["light"]))


def build():
    cg = cpu()
    start = perf_counter()
    if (
        not __debug__
        or sha(SOURCE / "design.md") != PLAN
        or any(p.exists() for p in (EXTRA, GOLD, DATA))
    ):
        raise ValueError("new reservation required")
    LOCAL.mkdir(parents=True, exist_ok=True)
    bank, probe = earlier.inputs(ORIGINAL)
    assert sha(earlier.PAIRS) == read(earlier.SOURCE)["truth"]
    old = read(earlier.PAIRS)
    assert len(probe) == len(bank) == len(old["keys"]) == 2315
    assert sorted(old["targets"]) == list(range(len(bank)))
    seen = earlier.prior()
    faces = [earlier.face(face) for face in earlier.FACES]
    assert [f[2]["file"] for f in faces] == [f["file"] for f in read(earlier.SOURCE)["fonts"]]
    new = earlier.face((FONT, 4))
    candidates = []
    prior = len(seen)
    # Recreate the original query and its matching entry from native masks, for exclusion only.
    for i, (u, val) in enumerate(zip(old["keys"], old["targets"], strict=True)):
        for j, image in ((0, probe.cells[i]), (1 if u in faces[1][1] else 2, bank.cells[val])):
            glyph, fp = earlier.item(faces[j][0], u)
            assert glyph.digest == image.digest
            seen.add(fp)
        candidates.append(earlier.item(new[0], u) if u in new[1] else None)
    eligible, dropped = survey(candidates, seen)
    assert len(eligible) + sum(dropped.values()) == len(probe)
    if not eligible:
        raise RuntimeError("no admissible query")
    assert len(set(candidates[i][1] for _, i, _ in eligible) - seen) == len(eligible)
    page = Folio(tuple(image for _, _, image in eligible))
    stamp = pack(page, EXTRA)
    assert unpack(EXTRA, stamp).fingerprint == page.fingerprint
    write(
        GOLD,
        dict(
            targets=[old["targets"][i] for _, i, _ in eligible],
            query_positions=[i for _, i, _ in eligible],
        ),
    )
    rec = dict(
        source=sha(__file__),
        design=PLAN,
        original=ORIGINAL,
        optical=earlier.OLD,
        font=new[2],
        light=stamp,
        enough=len(eligible) >= 512,
        truth=sha(GOLD),
        comparison_size=len(bank),
        earlier_masks=prior,
        excluded_masks=len(seen),
        exclusions=dropped,
        old_views_reproduced=2 * len(probe),
        cost=receipt(cg, start),
    )
    assert rec["cost"]["swap_bytes"] == 0 and rec["cost"]["seconds"] < 2400
    write(DATA, rec)
    print(sha(DATA), len(page), dropped, rec["cost"])


if __name__ == "__main__":
    build()
