"""Assign two unnamed book images to two arbitrary answer positions before prediction."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from time import perf_counter
import sys
import numpy as np

from radial.stream_folio import Glyph, Folio
from radial.stream_selection_base import lexicon
from radial.stream_atlas import luminance, normalize
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research import stream_dialogue_inputs as library, stream_reply_illustrations as practice
from research.emit_stream_dialogue_lookup import restore
from research import screen_stream_written_transfer as census
from research.reserve_stream_written_transfer import base, questions, PRIVATE, PUBLIC
from research import reserve_stream_written_transfer as first, reserve_stream_double_transfer as separate

SHEETS = "44def7ae7ff5486ed4427fd548ddc020a5739814d2784cb49ebe2369e71aa0c7"
DRAWINGS = "24c7471e9616291b15c5f912ccb52932de0858ad1e7904a9b07a8bd8887a53ba"
STUDY = PUBLIC / "enrollment.json"
ASK = PRIVATE / "features.json"
KEY = PRIVATE / "locations.json"
TILES = ("original", "pictures", "exchange")
BLANK = Glyph(32, 32, b"\xff" * 4096)
BOUND = (
    "research/enroll_stream_written_transfer.py",
    "research/emit_stream_dialogue_lookup.py",
    "research/stream_dialogue_inputs.py",
    "research/stream_reply_illustrations.py",
    "radial/stream_selection_base.py",
    "radial/stream_actions.py",
    "radial/stream_folio.py",
    "radial/stream_tape.py",
    "radial/stream_atlas.py",
)


def bind(pin):
    return dict(
        screen=pin,
        original=separate.PREVIOUS,
        extended=census.NOMINATED,
        plates=SHEETS,
        drawings=DRAWINGS,
        code={p: sha(p) for p in BOUND},
    )


def fields(row):
    return (
        ("group", row["group"]),
        ("passage", base.norm(row["context"])),
        *(("id", x) for x in row["ids"]),
        *(("question", base.norm(x)) for x in row["questions"]),
    )


def stream(a, b, codec, one, two):
    taken = set()
    for pool, kind, limit, rules in ((a, "original", 128, one), (b, "separate", 64, two)):
        # One queue per language, each in stored priority order.
        by = {k: [row for row in pool if row["language"] == k] for k in first.LANGUAGES}
        for lang, rows in by.items():
            assert sorted(x["rank"] for x in rows) == [x["rank"] for x in rows]
        for _ in range(limit):
            for lang, options in by.items():
                while options:
                    left = options.pop(0)
                    if kind == "original":
                        if not taken.isdisjoint(fields(left)):
                            continue
                        taken.update(fields(left))
                        yield kind, [left], left, rules[left["rank"]]
                        break
                    pair = compatible(left, options, taken, codec, rules, lang)
                    if not pair:
                        continue
                    j, joined, answers, names = pair
                    right = options.pop(j)
                    taken.update(names)
                    yield kind, [left, right], joined, answers
                    break


def individual(row):
    return {**row, "ids": [row["id"]], "questions": [row["question"]]}


def compatible(left, options, taken, codec, rules, lang):
    names = set(fields(individual(left)))
    if not names.isdisjoint(taken):
        return
    q = left["question"]
    a = rules[left["rank"]]["answers"]
    for j, right in enumerate(options):
        other = set(fields(individual(right)))
        b = rules[right["rank"]]["answers"]
        if not other.isdisjoint(taken | names) or not questions.unique(a, b):
            continue
        text = left["context"] + "\n\n" + right["context"]
        z = right["question"]
        coords = first.intervals(text, [dict(question=q, answers=a), dict(question=z, answers=b)])
        if not coords or len(text) + max(len(q), len(z)) + 6 > 4096:
            continue
        if any(len(codec.encode(questions.reading(text, ask, lang))) > 960 for ask in (q, z)):
            continue
        joined = dict(
            rank=base.signature([left["rank"], right["rank"]]),
            language=lang,
            context=text,
            ids=[left["id"], right["id"]],
            questions=[q, z],
        )
        return j, joined, dict(offsets=coords, answers=[a, b]), names | other


def marks(joint, addr, stamps):
    obj = restore(joint, library.FOLDER, addr)
    pictures = [g for g in obj.cells if g.text is None]
    bank = {g.digest: g.anonymous() for g in pictures}
    return tuple(bank[s] for s in stamps)


def plane(g):
    ink = normalize(luminance(g))
    if ink.shape != (48, 48) or not ink.any():
        raise ValueError("Blank picture")
    return sha256(ink.tobytes()).hexdigest()


def palette(joint):
    _, queries, books = library.projections(SHEETS)
    practice.certify(DRAWINGS)
    expected = read(practice.SOURCE)
    pixels = practice.HOME / "ink.npy"
    assert sha(practice.SOURCE) == practice.ORIGINAL and sha(pixels) == expected["assets"]["ink.npy"]
    ink = np.load(pixels, mmap_mode="r", allow_pickle=False)
    assert ink.shape == (55829, 48, 48) and ink.dtype == np.uint8
    forbidden = {sha256(p.tobytes()).hexdigest() for p in ink}
    rows = books[::12]
    assert len(rows) == 256 and len(queries) == 4 * len(rows)
    result = []
    observed = set()
    for row in sorted(rows, key=lambda r: base.signature([first.SALT, "drawing", r["record"]])):
        assert row["layout"] == "intact" and row["record"] not in observed
        cells = marks(joint, row["article"], row["bank"])
        pair = []
        planes = []
        observed.add(row["record"])
        for g in cells:
            key = plane(g)
            if key in forbidden or key in planes or joint.known(g) is not None:
                continue
            pair.append(g.digest)
            planes.append(key)
            if len(pair) == 2:
                break
        if len(pair) == 2:
            if int(base.signature([first.SALT, "orientation", row["record"]]), 16) % 2:
                pair.reverse()
                planes.reverse()
            result.append(dict(pictures=pair, planes=planes, article=row["article"], book=row["record"]))
    return result, dict(
        records=len(rows), training=len(ink), unique_training=len(forbidden), eligible=len(result)
    )


def spans(row, key):
    a, b = key["offsets"]
    text = row["context"]
    assert all(
        text[left:right] == ans[0] for (left, right), ans in zip((a, b), key["answers"], strict=True)
    )
    order = [0, 1] if a[0] < b[0] else [1, 0]
    u, v = sorted((a, b))
    chunks = [text[: u[0]], text[u[1] : v[0]], text[v[1] :]]
    assert v[0] >= u[1]
    return chunks, order


def images(joint, request):
    # All visual information for inference comes from these three pages
    # and the two questions. No nominal picture reading is provided.
    sp = joint.alphabet.spelling
    query = tuple(sp.render(q.encode()).strip_labels() for q in request["questions"])
    original = sp.render(request["context"].encode()).strip_labels()
    fragments = [sp.render(q.encode()).strip_labels().cells for q in request["chunks"]]
    left, right = marks(joint, request["article"], request["digests"])

    def joined(x, y):
        a, b, c = fragments
        return Folio((*a, x, *b, y, *c))

    return query, (original, joined(left, right), joined(right, left))


def trials(joint, request):
    query, pages = images(joint, request)
    for side, q in enumerate(query):
        empty = Folio((BLANK,) * len(q))
        for mode, page in zip(TILES, pages, strict=True):
            for erase, ask in enumerate((q, empty)):
                yield (side, mode, erase), ask, page


def enroll(joint, sources, images_list):
    for idx, (kind, items, row, key) in enumerate(sources):
        if idx >= len(images_list):
            break
        picture = images_list[idx]
        chunks, order = spans(row, key)
        rank = row["rank"]
        req = dict(
            rank=rank,
            context=row["context"],
            questions=row["questions"],
            chunks=chunks,
            digests=picture["pictures"],
            article=picture["article"],
        )
        question, frames = images(joint, req)
        digests = [p.fingerprint for p in frames]
        assert (
            len(set(digests)) == len(digests) == 3
            and max(map(len, frames)) + max(map(len, question)) + 6 <= 4096
        )
        release = dict(
            rank=rank,
            track=kind,
            language=row["language"],
            components=[s["group"] for s in items],
            visits=[s["address"] for s in items],
            source_ranks=[s["rank"] for s in items],
            ids=row["ids"],
            questions=[q.fingerprint for q in question],
            widths=[len(p) for p in frames],
            pages=digests,
            **picture,
        )
        yield req, dict(**key, rank=rank, slot=order), release


def requests(pin):
    if not __debug__ or sha(STUDY) != pin:
        raise ValueError("Authenticate the new panel")
    data = read(STUDY)
    binding = data["bindings"]
    if (
        binding != bind(binding["screen"])
        or sha(census.OUTPUT) != binding["screen"]
        or data["inputs"] != sha(ASK)
    ):
        raise ValueError("Changed input or program")
    rows = read(ASK)
    if [q["rank"] for q in rows] != [q["rank"] for q in data["cases"]]:
        raise ValueError("Wrong source order")
    return rows, data


def main(pin):
    start = perf_counter()
    root = cpu()
    if any(p.exists() for p in (STUDY, ASK, KEY)):
        raise FileExistsError(STUDY)
    a, b = census.screened(pin)
    assert sha(first.ANSWERS) == read(first.SIGNED)["references"]
    assert sha(separate.KEY) == read(separate.SIGNED)["references"]
    codec, joint = lexicon()
    candidates = list(stream(a, b, codec, read(first.ANSWERS), read(separate.KEY)))
    print(
        "Chosen passages",
        dict(Counter(k + "/" + r["language"] for k, _, r, _ in candidates)),
        flush=True,
    )
    bank, stats = palette(joint)
    entries = list(enroll(joint, candidates, bank))
    actual = list(joint_row for _, _, joint_row in entries)
    assert len(set(k for c in actual for k in c["components"])) == sum(
        map(lambda r: len(r["components"]), actual)
    )
    assert len(set(k for c in actual for k in c["ids"])) == len(actual) * 2
    write(ASK, [q for q, _, _ in entries])
    write(KEY, [key for _, key, _ in entries])
    proc = dict(
        bindings=bind(pin),
        inputs=sha(ASK),
        key=sha(KEY),
        bank=stats,
        proposed=len(candidates),
        counts=dict(Counter(c["track"] + "/" + c["language"] for c in actual)),
        cases=actual,
        cost=receipt(root, start),
    )
    assert not proc["cost"]["swap_bytes"] and proc["cost"]["seconds"] < 5400
    write(STUDY, proc)
    print("Reserved", proc["counts"], stats, sha(STUDY), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
