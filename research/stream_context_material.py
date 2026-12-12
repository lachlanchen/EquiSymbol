"""Unencoded historical drawings in disjoint real-language surroundings.

The paired file consumed at prediction time contains framed pixels and
exchange indices only. The source record and private answer key are separate.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata
import zipfile

import regex

from radial.stream_codec import StreamCodec, START, END
from radial.stream_folio import Folio, Glyph
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_actions import Alphabet, Spellings
from research.stream_legend import ROOT, EVIDENCE, ASSETS, read, write, sha
from research.stream_mixture import STORE, file_rows
from research.stream_heritage import TARGET, roster, original

P = EVIDENCE / "contextual"
D = ROOT / "contextual"
G = "wikipedia-zh"
OPT = EVIDENCE / "heritage"
SIGNS = OPT / "inventory.json"
SIGN_TEST = OPT / "test.json"
ORDINAL = EVIDENCE / "documents" / (G + ".json")
FIT = P / "fit.json"
PLAN = P / "plan.md"
BASE = {
    PLAN: "222a691cf830f5a1a54ef9d446750805d61c6fcfc5fad0d6c03299e70bf727ba",
    SIGNS: "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2",
    ORDINAL: "525f13344f8e7e664ceb7f97cf7c21dd3749fa7182b5829e913a2c71091355e7",
    ASSETS / "bytes.json": "98de8154a5583711163b1229caeb972dcd8a5fa31c4a4e8e209cad2c9d7ed4ed",
    EVIDENCE / "optical-lock.json": "fbb2e9f7d7414d94ca16c5a7ec75b3169d54a50eb67dba64419718ef85ef0341",
}
HAN = regex.compile(r"\p{Han}")
BIND = (
    Path("research/stream_context_material.py"),
    Path("research/stream_heritage.py"),
    Path("research/stream_mixture.py"),
    *[
        Path("radial") / f"stream_{s}.py"
        for s in ("folio", "raster", "actions", "codec", "tape", "factor_code")
    ],
)


def h(x):
    return hashlib.sha256(x).hexdigest()


def rank(*key):
    return h(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode())


def paths(split):
    if split not in ("dev", "test"):
        raise ValueError("Unavailable partition")
    return P / (split + ".json"), D / (split + ".zip"), D / (split + "-key.json")


def pins(split, fit=None, sign=None):
    files = BASE.copy()
    if split == "test":
        if not sign or not fit:
            raise ValueError("Require previous test and trained calibrator")
        files.update({SIGN_TEST: sign, FIT: fit})
    elif split != "dev" or fit or sign:
        raise ValueError("Unexpected study arm")
    if not __debug__ or any(sha(k) != v for k, v in files.items()):
        raise ValueError("Missing or unverified materials")
    if split == "test":
        if not all(sha(k) == v for k, v in read(FIT)["bindings"].items()):
            raise ValueError("Scorer changed")
        if not all(sha(k) == v for k, v in read(SIGN_TEST)["bindings"].items()):
            raise ValueError("Optics changed")
    for folder, f, members in (
        (TARGET, SIGNS, [split + ".jsonl", split + ".bits", "alphabet.json"]),
        (STORE / G, ORDINAL, [split + ".idx", split + ".u16"]),
    ):
        hashes = read(f)["files"]
        for item in members:
            expected = hashes[item]
            if sha(folder / item) != expected:
                raise ValueError("Inventory changed")
            files[folder / item] = expected
    files.update({p: sha(p) for p in (*BIND, ASSETS / "tiles" / "manifest.json")})
    return {str(k): v for k, v in files.items()}


def select(text, key, inventory, used):
    han = [HAN.fullmatch(c) is not None for c in text]
    okay = [unicodedata.category(c)[0] != "C" and c not in "\n\r\u2028\u2029" for c in text]
    best = None
    for i in range(24, len(text) - 4):
        c = text[i]
        if not han[i] or not inventory.get(c):
            continue
        a, b = i - 24, i + 5
        if not all(okay[a:b]) or sum(han[a:b]) < 9:
            continue
        rest = text[a:i] + text[i + 1 : b]
        if c in rest or rest in used:
            continue
        token = rank(key, i)
        if best is None or token < best[0]:
            best = (token, i, rest)
    if best is not None:
        used.add(best[2])
        return best[1]


def joint():
    codec = StreamCodec.load(ASSETS / "bytes.json")
    tiles = Tiles.load()
    return Joint(Alphabet.native(Spellings(tiles), codec)), codec


def data(split, fit=None, sign=None):
    path, art, key = paths(split)
    if any(p.exists() for p in (path, art, key)):
        raise FileExistsError("Earlier panel")
    bindings = pins(split, fit, sign)
    D.mkdir(exist_ok=True, parents=True)
    rows, tokens = file_rows(G, split)
    inventory = defaultdict(list)
    for r in roster(split):
        inventory[r["c"]].append(r)
    for pool in inventory.values():
        pool.sort(key=lambda r: rank(r["shape"], r["sha"], r["offset"]), reverse=True)
    layer, codec = joint()
    used = set()
    meta = []
    chosen = []
    with zipfile.ZipFile(art, "x") as bank, (TARGET / (split + ".bits")).open("rb") as stream:
        for ordinal, r in enumerate(rows):
            p, n = int(r["position"]), int(r["size"])
            seq = tokens[p : p + n]
            assert seq[0] == START and seq[-1] == END
            text = codec.decode(seq[1:-1].tolist())
            addr = bytes(r["key"]).hex()
            j = select(text, addr, inventory, used)
            if j is None:
                continue
            a, b = text[j - 24 : j], text[j + 1 : j + 5]
            example = inventory[text[j]].pop()
            g = Glyph.from_image(original(stream, example))
            ab = layer.alphabet.spelling.render(a.encode()).cells
            ac = layer.alphabet.spelling.render(b.encode()).cells
            x = Folio((*ab, g, *ac)).strip_labels()
            raw = x.framed(columns=16)
            back = Folio.read(raw)
            pr = layer.transfer(back)[0]
            assert x == back and pr.objects == ((24, 0),) and pr.cells.project() == a + "\ufffc" + b
            item = dict(
                ordinal=ordinal,
                key=addr,
                position=j,
                range=[p, n],
                head=text[j],
                window=text[j - 24 : j + 5],
                bpe=len(codec.encode(text[j])),
                drawing=example,
            )
            k = len(chosen)
            chosen.append(item)
            meta.append(dict(ordinal=k, raw=h(raw), surface=x.fingerprint))
            z = zipfile.ZipInfo(str(k) + ".png")
            bank.writestr(z, raw)
    if len(meta) < 2:
        raise RuntimeError("Not enough independent sources")
    for i, m in enumerate(meta):
        m["donor"] = next(
            j
            for k in range(1, len(meta))
            if chosen[(j := (i + k) % len(meta))]["head"] != chosen[i]["head"]
        )
    assert (
        len(meta)
        == len(used)
        == len({k["key"] for k in chosen})
        == len({k["drawing"]["shape"] for k in chosen})
    )
    write(key, chosen)
    result = dict(
        bindings=bindings,
        documents=len(rows),
        admitted=len(meta),
        characters=len({k["head"] for k in chosen}),
        archive=sha(art),
        references=sha(key),
        collections=Counter(r["drawing"]["source"] for r in chosen),
        tokens=Counter(r["bpe"] for r in chosen),
        cases=meta,
    )
    write(path, result)
    print(path, sha(path), {k: v for k, v in result.items() if k not in ("cases", "bindings")})


def frames(split, expected):
    card, file, _ = paths(split)
    if not expected or sha(card) != expected:
        raise ValueError("Unverified input")
    rec = read(card)
    if sha(file) != rec["archive"] or any(sha(k) != v for k, v in rec["bindings"].items()):
        raise ValueError("Changed source")
    with zipfile.ZipFile(file) as bank:
        assert bank.namelist() == [str(i) + ".png" for i in range(len(rec["cases"]))]
        for i, x in enumerate(rec["cases"]):
            raw = bank.read(str(i) + ".png")
            if x["ordinal"] != i or h(raw) != x["raw"]:
                raise ValueError("Altered source order")
            f = Folio.read(raw)
            assert f.fingerprint == x["surface"]
            yield f, x["donor"]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("split", choices=("dev", "test"))
    a.add_argument("--fit")
    a.add_argument("--sign")
    data(**vars(a.parse_args()))
