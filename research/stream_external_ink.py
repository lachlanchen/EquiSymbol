"""A one-shot picture lexicon entirely outside the model's ordinary ideograph lists."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import time
from zipfile import ZipFile, ZipInfo
from PIL import Image, ImageFont
import numpy as np
import regex
from fontTools.ttLib import TTFont

from radial.stream_folio import Folio, Glyph
from radial.stream_raster import Tiles, HOME
from research.stream_print_bank import check, inventory, BANK, QUERY, paint
from research.stream_legend import EVIDENCE, ROOT, FONTROOT, sha, read, write
from research.emit_stream_inline import cpu, receipt

PLAN = "efb1dc74cc3acbee4f1bf71ef8e229aad4bd978f9104c5b9ac648a6fe620e438"
OLD = "3ff64ab8f35d17f4df2b1d56a7378f35d6f6c45aefbf9f08ef7cf53385fdad16"
LOG = EVIDENCE / "ancient/outside"
OUT = ROOT / "ancient/outside"
SOURCE = LOG / "sources.json"
PAIRS = OUT / "truth.json"
FACES = (
    (FONTROOT / "opentype/noto/NotoSansCJK-Regular.ttc", 2),
    (FONTROOT / "truetype/hanazono/HanaMinA.ttf", 0),
    (FONTROOT / "truetype/hanazono/HanaMinB.ttf", 0),
)


def sha_in(x):
    return sha256(x).hexdigest()


def face(src):
    name, number = src
    with TTFont(name, fontNumber=number, lazy=True) as f:
        inventory = {
            c
            for c, g in f.getBestCmap().items()
            if f.getGlyphID(g) > 0 and regex.fullmatch(r"\p{Unified_Ideograph}", chr(c))
        }
    font = ImageFont.truetype(str(name), 64, index=number, layout_engine=ImageFont.Layout.BASIC)
    return font, inventory, dict(family=font.getname(), index=number, file=sha(name), n=len(inventory))


def item(font, key):
    layer = font.getmask(chr(key), "L")
    a = np.frombuffer(bytes(layer), dtype="u1").reshape(layer.size[::-1])
    if not a.size or not np.any(a):
        return None
    tile = paint(a)
    img = Image.fromarray(255 - np.pad(a, 4))
    g = Glyph.from_image(img)
    return g, sha_in(tile.tobytes())


def prior():
    check(OLD, BANK, QUERY)
    old = set()
    for file in (BANK, QUERY):
        with np.load(file, allow_pickle=False) as arrays:
            old.update(sha_in(a.tobytes()) for a in arrays["images"])
    return old


def select(pairs, owners, old):
    valid = []
    excluded = Counter()
    for c, q, s in pairs:
        if not (q and s):
            excluded["missing"] += 1
        elif q[1] in old or s[1] in old:
            excluded["seen"] += 1
        elif len(owners[q[1]]) > 1 or len(owners[s[1]]) > 1:
            excluded["ambiguous"] += 1
        elif q[1] == s[1]:
            excluded["identical"] += 1
        else:
            valid.append((c, q[0], s[0]))
    return valid, dict(excluded)


def ordered(items, index):
    prefix = b"question-v1/" if index == 1 else b"memory-v1/"
    return sorted(items, key=lambda t: sha256(prefix + bytes.fromhex(t[index].digest)).digest())


def packed(key, bank):
    f = OUT / (key + ".zip")
    if f.exists():
        raise FileExistsError("images are immutable")
    with ZipFile(f, "w") as z:
        for i, page in enumerate(bank.pages(columns=24, limit=192)):
            z.writestr(ZipInfo(f"{i:05}.png"), page)
    return dict(sha=sha(f), fingerprint=bank.fingerprint, cells=len(bank), bytes=f.stat().st_size)


def inputs(pin):
    if sha(SOURCE) != pin or sha(LOG / "plan.md") != PLAN:
        raise ValueError("wrong reservation")
    report = read(SOURCE)
    if report["n"] < 512 or report["source"] != sha(__file__):
        raise ValueError("unqualified source")
    out = []
    for key in ("reference", "probe"):
        f = OUT / (key + ".zip")
        stamp = report[key]
        if sha(f) != stamp["sha"]:
            raise ValueError("changed inputs")
        with ZipFile(f) as z:
            bank = Folio.join(z.read(k) for k in z.namelist())
        if (
            stamp["fingerprint"] != bank.fingerprint
            or len(bank) != report["n"]
            or any(c.text is not None for c in bank.cells)
        ):
            raise ValueError("non-optical input")
        out.append(bank)
    return out


def prepare():
    cg = cpu()
    start = time.perf_counter()
    if SOURCE.exists() or PAIRS.exists() or sha(LOG / "plan.md") != PLAN:
        raise ValueError("unrecognized experiment")
    OUT.mkdir(exist_ok=True, parents=True)
    optical = set(map(ord, inventory()))
    tiles = {ord(key) for key in Tiles.load().table if key is not None}
    faces = list(map(face, FACES))
    eligible = faces[0][1] & (faces[1][1] | faces[2][1])
    candidates = eligible - (optical | tiles)
    old = prior()
    owners = defaultdict(set)
    pairs = []
    for c in sorted(candidates):
        q = item(faces[0][0], c)
        s = item(faces[1 if c in faces[1][1] else 2][0], c)
        for kind in (q, s):
            if kind:
                owners[kind[1]].add(c)
        pairs.append((c, q, s))
    valid, why = select(pairs, owners, old)
    samples = ordered(valid, 1)[:8192]
    n = len(samples)
    refs = ordered(samples, 2)
    addr = {c: i for i, (c, _, _) in enumerate(refs)}
    targets = [addr[c] for c, _, _ in samples]
    payload = dict(keys=[c for c, _, _ in samples], targets=targets)
    write(PAIRS, payload)
    image_only = Folio(tuple(s for _, _, s in refs))
    questions = Folio(tuple(q for _, q, _ in samples))
    assert sorted(targets) == list(range(n)) and not (set(payload["keys"]) & (optical | tiles))
    report = dict(
        source=sha(__file__),
        plan=PLAN,
        fonts=[s[2] for s in faces],
        sizes=[len(optical), len(tiles)],
        tiles=sha(HOME / "manifest.json"),
        old=OLD,
        intersection=len(eligible),
        skipped=len(eligible) - len(candidates),
        outside=len(candidates),
        excluded=why,
        eligible=len(valid),
        n=n,
        supplementary=sum(c > 0xFFFF for c, _, _ in samples),
        reference=packed("reference", image_only),
        probe=packed("probe", questions),
        truth=sha(PAIRS),
        cost=receipt(cg, start),
    )
    assert len(candidates) == sum(why.values()) + len(valid)
    write(SOURCE, report)
    print(sha(SOURCE), n, report["supplementary"], report["outside"], why, report["cost"], flush=True)


if __name__ == "__main__":
    prepare()
