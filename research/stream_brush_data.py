"""Enumerate permitted glyph classes from historical, handwritten and typeset training sources."""

from __future__ import annotations
import time
import resource
import sys
from collections import Counter, defaultdict
from hashlib import blake2b, sha256
from io import BytesIO
import cv2
import numpy as np
import regex
from PIL import Image, ImageFont
from fontTools.ttLib import TTFont
from radial.glyph_sign import center, outline
from radial.glyph_pixels import ink_field
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write, BANK, EVIDENCE, CJK
from research.stream_cursive_sources import MANIFEST, BOOK, photos
from research.stream_heritage import TARGET, TEMP, roster
from research.stream_print_bank import OPT, LABELS, NOVEL, check as verify_letters
from research.stream_brush_fonts import PUBLIC, LOCAL, FACES, font, RECEIPT, inputs, PLAN

HIST = "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2"
HANDS = "f9835fca6154738d5a6d3af2f1947d70dbf74b98b0f35a540050b112a3dd7a6d"
MANUSCRIPT = "3ff64ab8f35d17f4df2b1d56a7378f35d6f6c45aefbf9f08ef7cf53385fdad16"
BRUSH = "17bfb013b4b2521d0f333efa799475131037d7af5f4aeb79fcdcfc957e654ecf"
LEGEND = "6dddde922084ab36db025a6638a85f6011c430c491149a8d2dd314f52514600e"
DATA = PUBLIC / "preparation.json"
TRAIN = LOCAL / "training.jsonl.gz"
DEV = LOCAL / "development.jsonl.gz"
EXTRA = LOCAL / "additional.u8"
LETTERS = LOCAL / "letters.json"
SOURCES = ("history", "hand", "brush", "manuscript", "print")
SAMPLING = ("training", "development")
STYLES = (
    "oracle",
    "bronze",
    "spring_autumn",
    "warring_states",
    "seal",
    "clerical",
    "liushutong",
    "NCCU",
    "MaShanZheng",
    "LiuJianMaoCao",
    "ZhiMangXing",
    "GuanGe",
    "print",
)
HAN = regex.compile(r"\p{Unified_Ideograph}")
NUMBER = 249524


def validate():
    if (
        sha(TEMP) != HIST
        or sha(MANIFEST) != HANDS
        or sha(RECEIPT) != BRUSH
        or sha(EVIDENCE / "legend.json") != LEGEND
    ):
        raise ValueError("Source receipt changed")
    data = read(RECEIPT)
    if data["files"] != inputs() or data["binding"] != PLAN:
        raise ValueError("Wrong font release")
    for root, doc in [(TARGET, TEMP), (BANK, EVIDENCE / "legend.json")]:
        for k, v in read(doc)["files"].items():
            if root == TARGET and not (k.startswith("fit.") or k == "alphabet.json"):
                continue
            if sha(root / k) != v:
                raise ValueError("Corrupt source " + k)
    return verify_letters(MANUSCRIPT, OPT, LABELS)


def selected():
    groups = defaultdict(list)
    seen = []
    for v in load_rows(BOOK, read(MANIFEST)["ledger"]):
        if v["split"] != "Training" or v["decision"] != "eligible":
            continue
        groups[v["label"]].append(v)
        seen.append(v)
    held = {
        min(v, key=lambda x: sha256(("ink-name/hold/" + x["sha"]).encode()).digest())["index"]
        for v in groups.values()
        if len(v) >= 3
    }
    assert len(seen) == 19827
    for r, raw in zip(seen, photos(r["oid"] for r in seen), strict=True):
        if sha256(raw).hexdigest() != r["sha"]:
            raise ValueError("JPEG changed")
        with Image.open(BytesIO(raw)) as im:
            x = ink_field(im)
        yield r["index"] in held, "hand", "NCCU", r["index"], r["label"], x


def drawn():
    for name in FACES:
        p = font(name)
        with TTFont(p, lazy=True) as tt:
            names = [
                chr(c)
                for c, g in tt.getBestCmap().items()
                if tt.getGlyphID(g) > 0 and HAN.fullmatch(chr(c))
            ]
        face = ImageFont.truetype(str(p), 64, layout_engine=ImageFont.Layout.BASIC)
        for c in sorted(names):
            mask = face.getmask(c, "L")
            x = np.frombuffer(bytes(mask), np.uint8).reshape(mask.size[::-1])
            yield name == "LongCang", "brush", name, ord(c), c, x.astype("f4") / 255


def manuscript(info):
    letters = LABELS.read_text()[NOVEL:]
    with np.load(OPT, allow_pickle=False) as f:
        ink = f["images"]
        codes = f["categories"]
        given = np.flatnonzero(f["manuscript"])
        assert (
            len(letters) == info["training_classes"]
            and len(np.unique(codes)) == len(letters)
            and int(codes.max()) == len(letters) - 1
        )
        assert len(given) == info["training_manuscript"]
        for i in given:
            yield False, "manuscript", "GuanGe", int(i), letters[codes[i]], ink[i].astype("f4") / 255


def printed():
    letters = read(BANK / "alphabet.json")["alphabet"]
    atlas = np.memmap(BANK / "atlas.bin", "u1", mode="r").reshape(-1, 48, 48)
    index = np.load(BANK / "index.npy", allow_pickle=False)[0, : len(CJK)]
    assert len(CJK) == 10 and index.shape[1] == len(letters)
    for i, c in enumerate(letters):
        if not HAN.fullmatch(c):
            continue
        for j in dict.fromkeys(index[:, i].tolist()):
            yield False, "print", "print", j, c, atlas[j].astype("f4") / 255


def history():
    with (TARGET / "fit.code").open("rb") as f:
        for j, r in enumerate(roster("fit")):
            shape = f.read(128)
            assert len(shape) == 128 and blake2b(shape, digest_size=16).hexdigest() == r["shape"]
            yield (
                shape,
                dict(c=r["c"], i=j, origin="history", style=r["stage"], source=j, shape=r["shape"]),
            )
        assert f.read(1) == b""


def first(x, c, d):
    if x not in d:
        d[x] = c
    elif d[x] != c:
        d[x] = None


def clean(train, dev, rows):
    seen = set()
    for test, shape, r in rows:
        if test:
            reason = "cross" if shape in train else "conflict" if not dev[shape] else None
        else:
            reason = "conflict" if not train[shape] else None
        if not reason:
            if shape in seen:
                reason = "repeat"
            else:
                seen.add(shape)
        yield test, r, reason


def build(plan):
    import itertools

    t = time.perf_counter()
    cv2.setNumThreads(1)
    if plan != PLAN or not __debug__ or any(p.exists() for p in (EXTRA, TRAIN, DEV, LETTERS, DATA)):
        raise ValueError("Check permit or existing inventory")
    info = validate()
    LOCAL.mkdir(exist_ok=True, parents=True)
    saved = {False: [], True: []}
    train = {}
    dev = {}
    for k, r in history():
        if k in train:
            raise ValueError("Historical split changed")
        train[k] = r["c"]
        saved[False].append(r)
    assert len(train) == NUMBER and len(saved[False]) == NUMBER
    print("history", len(train), round(time.perf_counter() - t, 2))
    issues = defaultdict(Counter)
    drawn_count = Counter()
    face_count = Counter()
    pending = []
    with EXTRA.open("xb") as out:
        for test, kind, style, address, c, x in itertools.chain(
            selected(), drawn(), manuscript(info), printed()
        ):
            tag = SAMPLING[test] + "." + kind
            drawn_count[tag] += 1
            face_count[style] += 1
            loc = center(x) if x.size else None
            if loc is None:
                issues[tag]["empty"] += 1
                continue
            tile, _ = loc
            shape = outline(tile)
            first(shape, c, dev if test else train)
            i = out.tell() // 2304
            out.write(tile)
            if i % 25000 == 0:
                print(style, i, round(time.perf_counter() - t, 2), flush=True)
            pending.append(
                (
                    test,
                    shape,
                    dict(
                        c=c,
                        origin=kind,
                        style=STYLES.index(style) if style in STYLES else -100,
                        i=NUMBER + i,
                        source=address,
                        shape=blake2b(shape, digest_size=16).hexdigest(),
                    ),
                )
            )
    for test, row, reason in clean(train, dev, pending):
        tag = SAMPLING[test] + "." + row["origin"]
        if reason:
            issues[tag][reason] += 1
        else:
            saved[test].append(row)
    labels = sorted(set(r["c"] for r in saved[False]))
    assert max(map(len, labels)) == 1
    ids = {s: i for i, s in enumerate(labels)}
    for a in saved.values():
        for r in a:
            r["label"] = ids.get(r["c"], -100)
    write(LETTERS, labels)
    assert len({r["shape"] for s in saved.values() for r in s}) == sum(map(len, saved.values()))
    parts = {}
    for b in (False, True):
        data = saved[b]
        parts[SAMPLING[b]] = {
            k: dict(
                n=len(sub),
                covered=sum(r["label"] >= 0 for r in sub),
                characters=len(set(r["c"] for r in sub)),
            )
            for k in SOURCES
            if (sub := [r for r in data if r["origin"] == k])
        }
    ok = (
        len(labels) >= 20000
        and parts["development"]["hand"]["n"] >= 1000
        and parts["development"]["brush"]["characters"] >= 2000
    )
    assets = {
        TRAIN.name: save_rows(TRAIN, saved[False]),
        DEV.name: save_rows(DEV, saved[True]),
        EXTRA.name: sha(EXTRA),
        LETTERS.name: sha(LETTERS),
    }
    write(
        DATA,
        dict(
            plan=plan,
            inputs=dict(history=HIST, hands=HANDS, manuscript=MANUSCRIPT, brush=BRUSH, legend=LEGEND),
            bindings={
                p: sha(p)
                for p in [
                    __file__,
                    "research/stream_brush_fonts.py",
                    "research/stream_cursive_sources.py",
                    "research/stream_print_bank.py",
                    "research/stream_heritage.py",
                    "radial/glyph_sign.py",
                    "radial/glyph_pixels.py",
                ]
            },
            files=assets,
            classes=len(labels),
            groups=parts,
            candidates=drawn_count,
            faces=face_count,
            excluded=issues,
            qualified=ok,
            wall=time.perf_counter() - t,
            cpu=time.process_time(),
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print("sealed", sha(DATA), len(labels), parts, flush=True)


def verified(pin, development=False):
    if sha(DATA) != pin:
        raise ValueError("Unknown training set")
    h = read(DATA)
    if not h["qualified"] or h["plan"] != PLAN or any(sha(k) != v for k, v in h["bindings"].items()):
        raise ValueError("Changed source")
    if sha(TEMP) != HIST or sha(TARGET / "fit.u8") != read(TEMP)["files"]["fit.u8"]:
        raise ValueError("Training shapes changed")
    if sha(EXTRA) != h["files"][EXTRA.name] or sha(LETTERS) != h["files"][LETTERS.name]:
        raise ValueError("Training atlas changed")
    path = DEV if development else TRAIN
    rows = list(load_rows(path, h["files"][path.name]))
    earlier = np.memmap(TARGET / "fit.u8", mode="r", dtype="u1").reshape(-1, 48, 48)
    extra = np.memmap(EXTRA, mode="r", dtype="u1").reshape(-1, 48, 48)
    assert len(earlier) == NUMBER
    return read(LETTERS), rows, (earlier, extra)


if __name__ == "__main__":
    build(*sys.argv[1:])
