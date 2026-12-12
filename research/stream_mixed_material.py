"""Materialize image-word occurrences without growing the global alphabet."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import time
import numpy as np
import cv2
from PIL import Image

from radial.stream_codec import StreamCodec, V, START, END, USER, ASSISTANT, PICTURE, READ, FORM, SOURCE
from radial.stream_local_words import lexicon, prepare, realize
from radial.stream_folio import Glyph, Folio
from radial.stream_atlas import normalize
from radial.stream_tape import Joint
from radial.stream_actions import Alphabet, Spellings
from radial.stream_raster import Tiles
from research import stream_alphabets as hand, stream_heritage as hist, stream_episodes as chat
from research.stream_mixed_cases import (
    choose,
    lookup,
    history,
    echo,
    excerpt,
    wrap,
    ASK,
    TITLE,
    pairs,
    splice,
)
from research.stream_kana_material import PLAN, PUBLIC, LOCAL
from research.stream_legend import ASSETS, sha, read, write

SEED = 744100
PROTOCOL = PUBLIC / "design.md"
RELEASE = PUBLIC / "training.json"
DIRECTORY = LOCAL / "training"
OG = "be79f4e76fe88a825f078d8765ed662f2aa81be352479768d7ffc68c67e43da4"
BOOK = "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2"
CHAT = "cb75a8d640afd143a96e5316396815f6c60e1992ed434d0e2e8031bb373da91b"
TASKS = ("hand", "stages", "span", "lexical")
N = (65536, 49152, 49152, 32768)
PARTS = ("fit", "dev")
INDEX = np.dtype(
    [("object", "<u4"), ("unique", "<u2"), ("positions", "<u2"), ("task", "u1"), ("zh", "u1")]
    + [
        (tag + field, "<u4" if field == "start" else "<u2")
        for tag in ("v", "h")
        for field in ("start", "prompt", "reply")
    ]
)


def bindings():
    if sha(hand.SOURCES) != OG or sha(hist.TEMP) != BOOK or sha(chat.RELEASE) != CHAT:
        raise ValueError("Source pin changed")
    paths = (
        PLAN,
        PROTOCOL,
        hist.TEMP,
        hand.SOURCES,
        chat.RELEASE,
        ASSETS / "tiles/manifest.json",
        ASSETS / "bytes.json",
        Path("research/stream_mixed_material.py"),
        Path("research/stream_mixed_cases.py"),
        Path("research/stream_episodes.py"),
        Path("research/stream_heritage.py"),
        Path("research/stream_alphabets.py"),
        Path("radial/stream_local_words.py"),
        Path("radial/stream_tape.py"),
        Path("radial/stream_atlas.py"),
        Path("radial/stream_codec.py"),
    )
    return {str(p): sha(p) for p in paths}


def language():
    codec = StreamCodec.load(ASSETS / "bytes.json")
    return codec, Joint(Alphabet.native(Spellings(Tiles.load()), codec))


def validate_heritage(part):
    if part not in PARTS or sha(hist.TEMP) != BOOK:
        raise ValueError("Use training-side historical shapes only")
    manifest = read(hist.TEMP)
    for ext in ("bits", "jsonl"):
        p = hist.TARGET / (part + "." + ext)
        if sha(p) != manifest["files"][p.name]:
            raise ValueError("Changed drawing archive")


class Library:
    """Deduplicate the original physical inputs, separately from encoder normalization."""

    def __init__(self, joint):
        self.joint = joint
        self.keys = {}
        self.sources = []
        self.norm = []
        self.records = []
        self.stats = Counter()
        self.members = {}

    def enroll(self, part, location, gray):
        cell = Glyph.from_image(Image.fromarray(gray))
        if cell.digest in self.keys:
            self.stats[part + " duplicate shape"] += 1
            return None
        if self.joint.known(cell) is not None:
            self.stats[part + " known tile"] += 1
            return None
        plane = normalize(gray)
        if not plane.any():
            self.stats[part + " blank"] += 1
            return None
        ix = len(self.norm)
        self.keys[cell.digest] = ix
        self.sources.append((part, location, cell.digest))
        self.norm.append(plane)
        self.records.append(gray)
        return ix

    def add(self, part):
        drawings = []
        within = defaultdict(list)
        for a, c, xx in hand.background(OG, part):
            ids = []
            for j, x in enumerate(xx):
                k = self.enroll(part, ("omni", a, c, j), x)
                if k is not None:
                    ids.append(k)
            if len(ids) >= 2:
                within[a].append(len(drawings))
                drawings.append(ids)
        all_sets = [x for x in within.values() if len(x) >= 10]
        forms = defaultdict(lambda: defaultdict(list))
        validate_heritage(part)
        with (hist.TARGET / (part + ".bits")).open("rb") as f:
            for j, r in enumerate(hist.roster(part)):
                if not 0 <= r["stage"] < 7:
                    continue
                group = forms[r["c"]][r["stage"]]
                if len(group) >= 3:
                    continue
                k = self.enroll(part, ("history", j), np.array(hist.original(f, r)))
                if k is not None:
                    group.append(k)
        eligible = []
        for c, chart in forms.items():
            ok = {k: v for k, v in chart.items() if v}
            if len(ok) >= 2:
                eligible.append((c, ok))
        self.stats.update(
            {
                part + " drawing classes": len(drawings),
                part + " charts": len(eligible),
                part + " alphabets": len(within),
                part + " chart sources": sum(len(v) for _, d in eligible for v in d.values()),
            }
        )
        self.members[part] = (drawings, all_sets, eligible, [a for x in drawings for a in x])

    def fetch(self, i):
        cell = Glyph.from_image(Image.fromarray(self.records[i]))
        assert cell.digest == self.sources[i][-1]
        return cell


def held(family):
    return "dev" if sha256(b"interleaved" + family).digest()[0] < 16 else "fit"


def retained():
    """Traverse only addresses retained in the released assistant training roster."""
    if sha(chat.RELEASE) != CHAT:
        raise ValueError("Wrong retained roster")
    cert = read(chat.RELEASE)
    used = chat.rows("fit", cert)
    for j, s in enumerate(cert["sources"]):
        name = s["task"]
        if s["part"] != "fit" or name not in {
            "spans/squad-doc",
            "spans/cmrc-doc",
            "shelf/books",
            "shelf/affix",
            "shelf/origin",
            "shelf/han-history",
            "shelf/morphology",
        }:
            continue
        if any(sha(f) != pin for f, pin in s["files"].items()):
            raise ValueError("Damaged selected-source table")
        rows = used[used["file"] == j]
        yield name, j, rows, chat.table(s), chat.symbols(s)


def content(t, ids, codec):
    if ids[0] != START or ids[-1] != END:
        raise ValueError("Wrong record boundary")
    first = ids.index(t) + 1
    return codec.decode(ids[first : ids.index(END, first)])


def texts(codec):
    # Group by text and family, then check that the training holdout is disjoint.
    rng = np.random.default_rng(SEED)
    passages = {p: defaultdict(list) for p in PARTS}
    docs = defaultdict(list)
    books = {p: defaultdict(list) for p in PARTS}
    heads = set()
    for task, j, rows, table, stream in retained():
        is_qa = task.startswith("spans/")
        if not is_qa:
            rows = rows[rng.choice(len(rows), min(len(rows), 16000), replace=False)]
        for r in rows:
            row = int(r["row"])
            s = table[row]
            assert int(r["offset"]) == int(s["offset"]) and int(s["n"]) == int(r["n"])
            fam = bytes(s["family"])
            i = int(r["offset"])
            data = (stream[i : i + int(r["n"])] & (V - 1)).tolist()
            if is_qa:
                doc = content(PICTURE if PICTURE in data else SOURCE, data, codec)
                if "[G" in doc:
                    continue
                q = content(USER, data, codec)
                a = content(ASSISTANT, data, codec)
                docs[task, doc].append((q, a, fam, j, row))
            else:
                if READ not in data or FORM not in data or SOURCE not in data:
                    continue
                key = codec.decode(data[data.index(READ) + 1 : data.index(FORM)]).strip()
                if (
                    not key
                    or key.casefold() in heads
                    or len(key) > 28
                    or not any(c.isalpha() for c in key)
                ):
                    continue
                response = content(SOURCE, data, codec)
                lines = [
                    x.strip()
                    for x in response.splitlines()
                    if 14 <= len(x) and "[G" not in x and not x.startswith("[")
                ]
                if not lines or "[G" in key or "\n" in key:
                    continue
                heads.add(key.casefold())
                books[held(fam)][task].append((key, choose(rng, lines), fam.hex(), j, row))
    for (task, doc), records in docs.items():
        parts = {held(r[2]) for r in records}
        if len(parts) != 1:
            continue
        spans = pairs(doc, [(q, a) for q, a, *_ in records])
        if len(spans) < 2:
            continue
        keep = [(r[2].hex(), r[3], r[4]) for r in records]
        passages[next(iter(parts))][int("cmrc" in task)].append((doc, spans, keep))
    print("passages", {p: [len(passages[p][i]) for i in range(2)] for p in PARTS})
    print("lexical", {p: {k: len(v) for k, v in x.items()} for p, x in books.items()})
    return passages, books


def draw(rng, task, zh, images, passages, books):
    writings, same, charts, individual = images
    merge = rng.random() < 0.22
    if task == 0:
        count = int(rng.integers(4, 11))
        if same and rng.random() < 0.25:
            alphabet = choose(rng, same)
            classes = [alphabet[int(i)] for i in rng.choice(len(alphabet), count, replace=False)]
            forbidden = set(classes)
            while len(classes) < 2 * count:
                cl = int(rng.integers(len(writings)))
                if cl not in forbidden:
                    classes.append(cl)
                    forbidden.add(cl)
        else:
            classes = rng.choice(len(writings), 2 * count, replace=False).tolist()
        picks = [choose(rng, writings[c]) for c in classes]
        row = int(rng.integers(count))
        query = picks[row]
        exact = rng.random() < 0.25
        if not exact:
            query = choose(rng, [i for i in writings[classes[row]] if i != query])
        legend = list(zip(picks[:count], picks[count:]))
        msg = lookup(
            legend,
            query,
            row,
            zh,
            int(rng.integers(len(ASK[zh]))),
            merge,
            choose(rng, (" → ", " → ", " → ", " = ", " : ")),
        )
        return msg, ["exact" if exact else "alternate", row, count]
    if task == 1:
        head, chart = choose(rng, charts)
        order = list(chart)
        rng.shuffle(order)
        drawing = [(k, choose(rng, chart[k])) for k in order]
        mode = rng.random()
        number = min(1 if mode < 0.42 else 2 if mode < 0.88 else 3, len(order))
        roles = [order[int(i)] for i in rng.choice(len(order), number, replace=False)]
        title = head if rng.random() < 0.4 else ""
        return (
            history(
                drawing, roles, zh, int(rng.integers(len(TITLE[zh][int(number > 1)]))), merge, title
            ),
            ["chart-" + str(number), head, order, roles],
        )
    if task == 2:
        doc, spans, sources = choose(rng, passages[zh])
        chosen = [individual[int(i)] for i in rng.choice(len(individual), len(spans), replace=False)]
        partial = bool(rng.integers(2))
        examples = splice(doc, spans, chosen, partial, rng)
        if examples is None:
            return None, ["incompatible"]
        candidates = [i for i, k in enumerate(spans) if not partial or k.width() > 1]
        if not candidates:
            return None, ["single_letters"]
        i = choose(rng, candidates)
        return examples[i], ["letter" if partial else "whole", i, [sources[k.row] for k in spans]]
    taskname = choose(rng, list(books))
    terms = books[taskname]
    if rng.random() < 0.5:
        n = min(int(rng.integers(3, 8)), len(terms))
        records = [terms[i] for i in rng.choice(len(terms), n, replace=False)]
        display = []
        pics = rng.choice(len(individual), n, replace=False)
        row = int(rng.integers(n))
        for j, (word, *_) in enumerate(records):
            if j:
                display.append("\n")
            display.extend((word, " → ", individual[int(pics[j])]))
        name = records[row][0]
        q = choose(
            rng,
            (f"{name}对应的图是什么？", f"给我{name}的图。")
            if zh
            else (f"Which symbol goes with {name}?", f"Show the picture for {name}."),
        )
        return wrap(display, (q,), (individual[int(pics[row])],), merge), [
            "find",
            taskname,
            [k[2:] for k in records],
        ]
    word, value, *ref = choose(rng, terms)
    pictures = [choose(rng, individual) for _ in range(int(rng.integers(1, 5)))]
    if len(pictures) > 1 and rng.random() < 0.25:
        pictures[-1] = pictures[0]
    just_pics = bool(rng.integers(2))
    msg = echo(excerpt(value, int(rng.integers(12, 43))), pictures, zh, rng, just_pics)
    return msg, ["copy_images" if just_pics else "copy_all", taskname, ref]


def inspect_one(joint, msg, a, b, fetch):
    def visual(line):
        return line.render(joint.alphabet.spelling, fetch)

    request = (visual(msg.page), visual(msg.user)) if msg.page is not None else (visual(msg.user),)
    wrapped = prepare(joint, *request)
    assert wrapped.images.fingerprint == Folio(tuple(fetch(k) for k in a.objects)).fingerprint
    target = visual(msg.answer).fingerprint
    for is_handle, row in enumerate((a, b)):
        assert wrapped.bind(joint, handles=bool(is_handle)).prompt == row.prompt
        r = realize(joint, wrapped.images, row.target, handles=bool(is_handle))
        assert r.visual.fingerprint == target and r.stop == "eos"


def realize_part(part, lib, words, passages, books, directory, counts):
    rng = np.random.default_rng(SEED + PARTS.index(part))
    stats = {}
    matrix = np.empty(sum(counts), dtype=INDEX)
    offsets = [0, 0, 0]
    e = 0
    with ExitStack() as stack:
        f, o, v, h = [
            stack.enter_context((directory / (part + "." + ext)).open("wb"))
            for ext in ("jsonl", "u32", "v.u16", "h.u16")
        ]
        for task, goal in enumerate(counts):
            census = Counter()
            seen = set()
            tried = 0
            while len(seen) < goal:
                tried += 1
                if tried > 5 * goal:
                    raise ValueError(("Insufficient candidates", part, task, dict(census)))
                zh = len(seen) % 2
                request, ref = draw(rng, task, zh, lib.members[part], passages, books)
                if request is None:
                    census[ref[0]] += 1
                    continue
                a = request.bind(words)
                b = request.bind(words, handles=True)
                if max(a.length, b.length) > 1024 or max(len(a.target), len(b.target)) > 48:
                    census["outside length"] += 1
                    continue
                if a.objects != b.objects or not a.positions or not any(i >= V for i in a.target):
                    raise ValueError("Missing image input or output")
                picture_bytes = np.array(a.objects, dtype="<u4").tobytes()
                first = np.array(a.prompt + a.target, dtype="<u2").tobytes()
                second = np.array(b.prompt + b.target, dtype="<u2").tobytes()
                key = sha256(first + picture_bytes).digest()
                if key in seen:
                    census["rejected repeat"] += 1
                    continue
                if len(seen) % 1024 == 0:
                    inspect_one(lib.joint, request, a, b, lib.fetch)
                    census["carrier checks"] += 1
                seen.add(key)
                matrix[e] = (
                    offsets[0],
                    len(a.objects),
                    len(a.positions),
                    task,
                    zh,
                    offsets[1],
                    len(a.prompt),
                    len(a.target),
                    offsets[2],
                    len(b.prompt),
                    len(b.target),
                )
                f.write((json.dumps(ref, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
                o.write(picture_bytes)
                v.write(first)
                h.write(second)
                offsets[0] += len(a.objects)
                offsets[1] += len(a.prompt) + len(a.target)
                offsets[2] += len(b.prompt) + len(b.target)
                e += 1
                census[ref[0]] += 1
                census["training reply images"] += sum(j >= V for j in a.target)
                if task == 3:
                    census[ref[1]] += 1
                if len(seen) % 8192 == 0:
                    print(part, TASKS[task], len(seen), flush=True)
            stats[TASKS[task]] = dict(count=goal, attempted=tried, sources=dict(census))
    assert e == sum(counts) and max(offsets) < 2**32
    np.save(directory / (part + ".npy"), matrix, allow_pickle=False)
    for tag in ("v", "h"):
        lengths = matrix[tag + "prompt"].astype(np.int32) + matrix[tag + "reply"] - 1
        stats[tag] = dict(
            context=int(lengths.sum()),
            max=int(lengths.max()),
            p50=float(np.median(lengths)),
            p95=float(np.percentile(lengths, 95)),
            supervised=int(matrix[tag + "reply"].sum()),
        )
    return stats


def prepare_training():
    cv2.setNumThreads(1)
    t = time.monotonic()
    if (
        RELEASE.exists()
        or sha(PROTOCOL) != "e92d3009bb7b233f2e830743bdce5427f4fe480a4e02f7456e13fd9516e4ede7"
    ):
        raise ValueError("Preserve training preparation and protocol")
    pins = bindings()
    codec, joint = language()
    words = lexicon(codec)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    passages, books = texts(codec)
    lib = Library(joint)
    for part in PARTS:
        lib.add(part)
    np.save(DIRECTORY / "ink.npy", np.stack(lib.norm), allow_pickle=False)
    with (DIRECTORY / "originals.jsonl").open("w") as f:
        for record in lib.sources:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    totals = {}
    eligibility = {}
    for part in PARTS:
        docs = passages[part]
        terms = books[part]
        families = {fam for records in docs.values() for _, _, q in records for fam, *_ in q}
        families.update(fam for records in terms.values() for _, _, fam, *_ in records)
        eligibility[part] = dict(
            paragraphs=[len(docs[i]) for i in range(2)],
            lexical={t: len(v) for t, v in terms.items()},
            families=len(families),
        )
        target = tuple(n if part == "fit" else n // 64 for n in N)
        totals[part] = realize_part(part, lib, words, docs, terms, DIRECTORY, target)
    if pins != bindings():
        raise ValueError("Changed preparation sources")
    files = {p.name: sha(p) for p in sorted(DIRECTORY.iterdir()) if p.is_file()}
    release = dict(
        seed=SEED,
        bindings=pins,
        files=files,
        requests=totals,
        eligibility=eligibility,
        images=len(lib.norm),
        shapes=dict(lib.stats),
        sets=TASKS,
        seconds=time.monotonic() - t,
    )
    write(RELEASE, release)
    print(RELEASE, sha(RELEASE))


def verified(pin):
    if not pin or sha(RELEASE) != pin:
        raise ValueError("Unexpected training release")
    h = read(RELEASE)
    if h["bindings"] != bindings() or any(sha(DIRECTORY / k) != v for k, v in h["files"].items()):
        raise ValueError("Changed training source")
    return h


if __name__ == "__main__":
    prepare_training()
