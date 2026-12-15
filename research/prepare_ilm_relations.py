"""Keep transfer names separate from anonymous ordered pictures."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np
from research import probe_ilm_alphabet as alphabet, prepare_ilm_impressions as data
from research.stream_legend import read, sha, write

PUBLIC = data.PUB / "relations"
LOCAL = data.HOME / "relations"
BANK = LOCAL / "transfer"
PLAN = PUBLIC / "protocol.md"
PREP = PUBLIC / "preparation.json"
SIGN = "c6436b80f610b28612e4b5b026a173252db549b57c452b2bb4892b5f51c99888"
PAST = "eca657b738ebe2d3fd5a2e5477bd27d3a6b41ea53be940c7530f718dfcbfa315"
FACES = {
    "liu": (data.BRUSH / "liujianmaocao/LiuJianMaoCao-Regular.ttf", 0),
    "ming": (data.FONTS / "arphic-bsmi00lp/bsmi00lp.ttf", 0),
    "hana": (data.FONTS / "hanazono/HanaMinA.ttf", 0),
    "serif-tc": (data.NOTO / "NotoSerifCJK-Regular.ttc", 3),
}
EXTRAS = ("hana", "serif-tc")
PANELS = (*data.TEST, *FACES)
LABEL = "intended.json"
KEYS = ("base", "extended")


def gallery(face):
    return "extended" if face in EXTRAS else "base"


class Alternate(data.Face):
    def __init__(self, face):
        path, index = FACES[face]
        with data.TTFont(path, fontNumber=index, lazy=True) as info:
            self.characters = {
                c: info.getGlyphID(name) for c, name in info.getBestCmap().items() if name != ".notdef"
            }
        self.font = data.ft.Face(str(path), index=index)
        self.font.set_pixel_sizes(0, data.POINT)


def digest(pin):
    if not __debug__ or sha(PLAN) != SIGN or sha(alphabet.RESULT) != PAST:
        raise ValueError("original visual gallery and protocol required")
    assert (
        read(alphabet.RESULT)["bindings"]["grade"]
        == "02b72d474ae8348e297fa758a95c1ff39787baf815de8c9a518ba05bf76421ac"
    )
    prior = data.access(
        pin,
        ("fit.u8", "addresses.json", "keys.json", "train_order.json", *(k + ".u8" for k in data.PANELS)),
    )
    assert prior["source"] == data.binding()
    return dict(
        protocol=SIGN,
        original=pin,
        prior=PAST,
        code=sha(Path(__file__)),
        fonts={k: dict(name=p.name, number=i, sha=sha(p)) for k, (p, i) in FACES.items()},
    )


def order(label, face):
    return sha256(f"relation-test/{face}/{label}".encode("ascii")).digest()


def choose(font, codes, forbidden, for_tag):
    rendered = {c: font.view(c) for c in codes}
    times = Counter(rendered.values())
    drop = Counter()
    kept = {}
    for c, p in rendered.items():
        if p is None or p == data.BLANK:
            drop["unavailable"] += 1
        elif times[p] > 1:
            drop["ambiguous"] += 1
        else:
            for reason, banned in forbidden.items():
                if p in banned:
                    drop[reason] += 1
                    break
            else:
                kept[c] = p
    assert len(kept) + sum(drop.values()) == len(codes)
    return dict(sorted(kept.items(), key=lambda kv: order(kv[0], for_tag))), dict(drop)


def masks(file):
    with file.open("rb") as handle:
        while True:
            ink = handle.read(data.AREA)
            if not ink:
                break
            if len(ink) != data.AREA:
                raise ValueError("short image")
            yield ink


def prepare(dest):
    shapes, ids, _ = data.alphabet()
    ordered = sorted(shapes, key=alphabet.order)
    assert len(ordered) == 20975
    data.dump(dest / "base.u8", (shapes[c] for c in ordered))
    seen = set(masks(data.BANK / "fit.u8")) - {data.BLANK}
    assert len(seen) == 112062
    earlier = set().union(*(set(masks(data.BANK / (k + ".u8"))) for k in data.PANELS))
    keyset = set(shapes.values())
    assert not (seen & earlier or keyset & earlier)
    blocked = dict(reference=keyset, training=seen, earlier_query=earlier)
    ext, lost = choose(data.Face("reference"), range(0x3400, 0x4DC0), blocked, "bank")
    assert len(ext) > 0
    data.dump(dest / "extra.u8", ext.values())
    keyset.update(ext.values())
    assert len(keyset) == len(shapes) + len(ext)
    position = {v: j for j, v in enumerate(ordered + list(ext))}
    assert set(ids["transfer"]).isdisjoint(read(data.BANK / "train_order.json"))
    records = {}
    answers = {}
    mapping = read(data.BANK / "addresses.json")
    from_ids = read(data.BANK / "keys.json")["transfer"]
    assert set(from_ids) == set(ids["transfer"])
    for face in PANELS:
        key = gallery(face)
        domain = list(ext) if key == "extended" else ids["transfer"]
        if face in data.TEST:
            chosen = [from_ids[i] for i in mapping[face]]
            assert len(chosen) == sum(1 for _ in masks(data.BANK / (face + ".u8")))
            excluded = read(data.PREP)["panels"][face]["excluded"]
        else:
            candidates, excluded = choose(Alternate(face), domain, blocked, face)
            chosen = list(candidates)
            data.dump(dest / (face + ".u8"), candidates.values())
            earlier.update(candidates.values())
        values = [position[c] for c in chosen]
        assert len(values) == len(set(values)) and sorted(values) == sorted(set(values))
        assert len(values) + sum(excluded.values()) == len(domain)
        answers[face] = values
        records[face] = dict(
            gallery=key,
            domain=len(domain),
            kept=len(values),
            excluded=excluded,
            qualified=len(values) >= 512,
        )
        print(face, records[face], flush=True)
    write(dest / LABEL, answers)
    return dict(
        base=len(ordered),
        extended=len(position),
        extra_count=len(ext),
        extra_exclusions=lost,
        faces=records,
    )


def validate(pin, *, labels=False):
    if not __debug__ or sha(PREP) != pin:
        raise ValueError("source digest required")
    f = read(PREP)
    assert f["bindings"] == digest(f["bindings"]["original"])
    names = {"base.u8", "extra.u8", *(face + ".u8" for face in FACES)}
    assert set(f["files"]) == names | {LABEL}
    if labels:
        names.add(LABEL)
    for name in names:
        assert sha(BANK / name) == f["files"][name]
    return f


def images(pin):
    f = validate(pin)

    def read_image(label):
        folder = data.BANK if label in data.TEST else BANK
        return np.fromfile(folder / (label + ".u8"), np.uint8).reshape(-1, 32, 32)

    p = {k: read_image(k) for k in ("base", "extra", *PANELS)}
    assert len(p["base"]) == f["base"] and len(p["extra"]) == f["extra_count"]
    for name in PANELS:
        assert len(p[name]) == f["faces"][name]["kept"]
    assert all((x.max(axis=(1, 2)) > 0).all() for x in p.values())
    return f, p


def main(pin):
    start = perf_counter()
    root = data.cpu()
    if BANK.exists() or PREP.exists():
        raise FileExistsError(BANK)
    b = digest(pin)
    LOCAL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        folder = Path(tmp) / "materials"
        folder.mkdir()
        summary = prepare(folder)
        files = {p.name: sha(p) for p in folder.iterdir()}
        assert digest(pin) == b
        cost = data.receipt(root, start)
        assert cost["seconds"] < 2700 and not cost["swap_bytes"]
        folder.rename(BANK)
        write(PREP, dict(bindings=b, **summary, files=files, cost=cost))
        print(sha(PREP), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
