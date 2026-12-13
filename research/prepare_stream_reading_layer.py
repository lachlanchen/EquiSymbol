"""Select real independent cell sequences for a visual input adapter. Store only local addresses."""

from collections import Counter
import hashlib
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import unicodedata

import numpy as np
from fontTools.ttLib import TTFont
from PIL import ImageFont

from radial.stream_codec import StreamCodec, LIMIT
from radial.stream_dialogue import ID_MASK
from research import stream_episodes as episodes
from research.stream_legend import ROOT, EVIDENCE, ASSETS, FONTROOT, sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.marks_stream_visual_selection import Face

DESIGN = "98b75f9e42139ea99271f80b41a8006fad8457c7e7a1dc5ed68663d8e6e85505"
SOURCE = "cb75a8d640afd143a96e5316396815f6c60e1992ed434d0e2e8031bb373da91b"
BASE = "78cb55b8fc05ee0a1e3728b88b88b9c451928b22ce4c66b6c8260326a4fb1a9b"
PUBLIC = EVIDENCE / "reading-layer"
LOCAL = ROOT / "reading-layer"
DOC = PUBLIC / "sources.json"
FILES = LOCAL / "sources"
OLD = Path("ancient/manuscripts/reading")
HERE = "research/prepare_stream_reading_layer.py"
CODE = ASSETS / "bytes.json"
SEED = 2355101
SIZE = 192
UNK = 65535
TYPE = [
    ("noto", FONTROOT / "opentype/noto/NotoSansCJK-Medium.ttc", 2),
    ("serif", FONTROOT / "opentype/noto/NotoSerifCJK-SemiBold.ttc", 2),
    ("kai", FONTROOT / "truetype/arphic/ukai.ttc", 0),
    ("nom", ROOT / OLD / "NomNaTong-Regular.ttf", 0),
    ("roman", FONTROOT / "truetype/liberation/LiberationSerif-Regular.ttf", 0),
    ("italic", FONTROOT / "truetype/liberation/LiberationSans-Italic.ttf", 0),
    ("bold", FONTROOT / "truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ("latin", FONTROOT / "truetype/noto/NotoSans-Regular.ttf", 0),
    ("a", FONTROOT / "truetype/hanazono/HanaMinA.ttf", 0),
    ("b", FONTROOT / "truetype/hanazono/HanaMinB.ttf", 0),
]
DEV = ("light", FONTROOT / "opentype/noto/NotoSansCJK-DemiLight.ttc", 2)
# Labels used as training targets are kept out of the runtime image encoder.
BLOCK = np.dtype(
    [
        ("episode", "<u4"),
        ("segment", "<u2"),
        ("piece", "<u2"),
        ("offset", "<u8"),
        ("n", "<u2"),
        ("family", "V16"),
    ]
)


def bindings():
    state = {
        str(z): sha(z)
        for z in (
            HERE,
            CODE,
            "research/marks_stream_visual_selection.py",
            "research/stream_episodes.py",
            "radial/stream_dialogue.py",
            "radial/stream_codec.py",
            "research/stream_turns.py",
            episodes.RELEASE,
            PUBLIC / "design.md",
            EVIDENCE / OLD / "choice.json",
            ROOT / OLD / "selected.npz",
        )
    }
    if (
        not __debug__
        or state[str(episodes.RELEASE)] != SOURCE
        or state[str(PUBLIC / "design.md")] != DESIGN
        or state[str(EVIDENCE / OLD / "choice.json")] != BASE
    ):
        raise ValueError("source release required")
    assert read(EVIDENCE / OLD / "choice.json")["codes"] == state[str(ROOT / OLD / "selected.npz")]
    return dict(
        source=state, fonts={k: dict(name=p.name, face=i, sha256=sha(p)) for k, p, i in [*TYPE, DEV]}
    )


def face(spec):
    _, file, index = spec
    target = object.__new__(Face)
    with TTFont(file, fontNumber=index, lazy=True) as source:
        target.vocab = {i for i, g in source.getBestCmap().items() if source.getGlyphID(g)}
    target.font = ImageFont.truetype(str(file), 28, index=index, layout_engine=ImageFont.Layout.BASIC)
    return target


def characters(hist):
    with np.load(ROOT / OLD / "selected.npz", allow_pickle=False) as z:
        letters = z["letters"].tobytes().decode("utf8")
    assert len(set(letters)) == len(letters) == 32697 and all(ord(x) >= 128 for x in letters)
    letters += "".join(chr(i) for i in range(32, 127))
    taken = set(letters)
    order = sorted(
        (
            x
            for x in hist
            if x not in taken and x.isprintable() and not unicodedata.category(x).startswith("C")
        ),
        key=lambda x: (-hist[x], ord(x)),
    )
    # A missing outline and an unencoded print have no supervised character ID.
    ok = set()
    for spec in TYPE:
        f = face(spec)
        for v in order:
            if v not in ok and f.draw(v) is not None:
                ok.add(v)
    extra = [v for v in order if v in ok][:2048]
    names = letters + "".join(extra)
    assert len(set(names)) == len(names) <= 193**2
    return names, len(order), len(extra)


def choose(rows, split, files):
    rng = np.random.Generator(np.random.PCG64(SEED + int(split == "dev")))
    selected = []
    # Choose within tasks since a held family can have been moved together across partitions.
    group = {}
    for z in sorted(np.unique(rows["file"])):
        group.setdefault(files[z]["task"], []).append(z)
    for task, entries in sorted(group.items()):
        keep = np.flatnonzero(np.isin(rows["file"], entries))
        chosen = rng.choice(keep, min(len(keep), 6144 if split == "fit" else 128), replace=False)
        selected.extend(map(int, chosen))
    return np.asarray(sorted(selected, key=lambda i: (rows["file"][i], int(rows["offset"][i]))))


def pieces(seq, codec, stat):
    for regular, part in groupby(seq, key=lambda x: x < LIMIT):
        if not regular:
            continue
        idx = list(part)
        try:
            string = codec.decode(idx)
        except UnicodeDecodeError:
            stat["invalid_utf8"] += 1
            stat["lost_symbols"] += len(idx)
            continue
        normalized = "".join(" " if q.isspace() else q for q in string)
        stat["whitespace_changed"] += sum(c != d for c, d in zip(string, normalized, strict=True))
        if normalized:
            yield normalized


def stage(split, dest, card, codec, history, seen):
    rows = episodes.rows(split, card)
    files = card["sources"]
    selection = choose(rows, split, files)
    aggregates = Counter()
    breakdown = {}
    records = []
    tally = Counter()
    pos = 0
    groups = set()
    seen_dev = set()
    with (dest / (split + ".utf32")).open("wb") as f:
        for src, ids in groupby(selection, key=lambda i: int(rows[i]["file"])):
            slot = files[src]
            name = slot["task"]
            for key, pin in slot["files"].items():
                if sha(key) != pin:
                    raise ValueError("changed episode bytes")
            table, tape = episodes.table(slot), episodes.symbols(slot)
            stats = Counter()
            for i in ids:
                item = rows[i]
                idx = table[item["row"]]
                off, n = int(item["offset"]), int(item["n"])
                assert off == idx["offset"] and n == idx["n"]
                family = idx["family"].tobytes()
                if family in history:
                    raise ValueError("family overlap")
                groups.add(family)
                stats["episodes"] += 1
                seq = (tape[off : off + n] & ID_MASK).tolist()
                for k, s in enumerate(pieces(seq, codec, stats)):
                    for q, left in enumerate(range(0, len(s), SIZE)):
                        run = s[left : left + SIZE]
                        data = run.encode("utf-32le")
                        digest = hashlib.blake2b(data, digest_size=24).digest()
                        if split == "fit":
                            seen.add(digest)
                        elif digest in seen or digest in seen_dev:
                            stats["repeated_fit" if digest in seen else "repeated_dev"] += 1
                            continue
                        else:
                            seen_dev.add(digest)
                        records.append((int(i), k, q, pos, len(run), family))
                        pos += len(run)
                        f.write(data)
                        stats["cells"] += len(run)
                        stats["examples"] += 1
                        tally.update(run)
            del table, tape
            breakdown.setdefault(name, Counter()).update(stats)
            aggregates.update(stats)
    assert pos == sum(tally.values()) == aggregates["cells"] and len(records) == aggregates["examples"]
    blocks = np.array(records, dtype=BLOCK)
    np.save(dest / (split + ".npy"), blocks, allow_pickle=False)
    return (
        dict(tasks=breakdown, counts=aggregates, families=len(groups), types=len(tally)),
        tally,
        groups,
    )


def encode(dest, split, labels):
    source = dest / (split + ".utf32")
    x = np.memmap(source, dtype="<u4", mode="r")
    y = np.full(0x110000, UNK, dtype="<u2")
    y[[ord(v) for v in labels]] = np.arange(len(labels))
    missing = 0
    h = hashlib.sha256()
    with (dest / (split + ".u16")).open("wb") as out:
        for k in range(0, len(x), 1 << 20):
            r = x[k : k + (1 << 20)]
            h.update(r.tobytes())
            data = y[r]
            missing += int((data == UNK).sum())
            out.write(data.tobytes())
    del x
    # This temporary file is generated in this job and never persists outside the private scratch folder.
    source.unlink()
    return dict(missing=missing, text_sha256=h.hexdigest())


def verified(digest):
    if not __debug__ or sha(DOC) != digest:
        raise ValueError("need original sources")
    card = read(DOC)
    assert card["bindings"] == bindings() and all(sha(FILES / k) == v for k, v in card["files"].items())
    return card


def main(stamp):
    group = cpu()
    t = perf_counter()
    if stamp != DESIGN or DOC.exists() or FILES.exists():
        raise ValueError("check design or existing material")
    LOCAL.mkdir(exist_ok=True)
    prereq = bindings()
    card = read(episodes.RELEASE)
    codec = StreamCodec.load(CODE)
    assert codec.sha == card["alphabet"]
    seen = set()
    with TemporaryDirectory(dir=LOCAL) as tmp:
        dest = Path(tmp)
        fit, counts, groups = stage("fit", dest, card, codec, set(), seen)
        assert set(x.split("/")[0] for x in fit["tasks"]) == set(episodes.SETS)
        print("fit", fit["counts"], len(seen), "time", round(perf_counter() - t, 3), flush=True)
        alphabet, eligible, extra = characters(counts)
        (dest / "alphabet.txt").write_text(alphabet, encoding="utf8")
        fit.update(encode(dest, "fit", alphabet))
        dev, _, _ = stage("dev", dest, card, codec, groups, seen)
        dev.update(encode(dest, "dev", alphabet))
        out = dict(
            bindings=prereq,
            fit=fit,
            dev=dev,
            classes=len(alphabet),
            additional=extra,
            candidates=eligible,
            unique_fit=len(seen),
            seed=SEED,
            window=SIZE,
            files={k.name: sha(k) for k in sorted(dest.iterdir())},
        )
        dest.rename(FILES)
    out["cost"] = receipt(group, t)
    write(DOC, out)
    print(sha(DOC), out["classes"], fit["missing"], dev["counts"], out["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
