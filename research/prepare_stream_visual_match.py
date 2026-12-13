"""Table and intervention construction over sealed ink, without running the writer."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import sys
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image

from research import stream_tablets as clay
from research import stream_unlisted_alphabets as omni
from research import grade_stream_writing as writing
from research import prepare_stream_writing_test as images
from research.emit_stream_writing import IMAGES
from research.stream_exam_kit import load_rows, save_rows
from research.stream_unlisted_alphabets import CLAY, PUB, LOCAL, sha, write, read, cpu, receipt
from research.train_stream_visual_match import attest

SOURCE = PUB / "evaluation.json"
GOLD = LOCAL / "key.jsonl.gz"
CASES = LOCAL / "cases.jsonl.gz"
TABLES = LOCAL / "tables.jsonl.gz"
SHAPES = LOCAL / "shapes.jsonl.gz"
PIXELS = LOCAL / "rgba.bin"
CHANGES = ("second", "shift", "rotate", "exact")
SEED = 841101
N = 8
PROGRAMS = (
    "research/prepare_stream_visual_match.py",
    "research/prepare_stream_writing_test.py",
    "research/grade_stream_writing.py",
    "research/stream_unlisted_alphabets.py",
    "research/stream_tablets.py",
    "research/stream_mixed_cases.py",
)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Recording:
    address: int
    source: str
    label: str
    hand: str
    size: tuple[int, int]
    rgba: str
    comparison: str | None

    @property
    def image(self):
        return self.size, self.rgba

    @property
    def written(self):
        return self.hand.strip().lower() not in (
            "",
            "none",
            "unknown",
            "null",
            "na",
            "nan",
            "不详",
            "不詳",
            "佚名",
            "無名氏",
            "无名氏",
            "不明",
            "未知",
            "-",
            "?",
        )


def alternatives(recordings, source):
    """Every allowed support and query. No score-based image exclusion."""
    rows = []
    for a in recordings:
        for b in recordings:
            if a.image == b.image:
                continue
            if (
                source == "clay"
                or source == "stust"
                or source in ("bei", "tie")
                and a.written
                and b.written
            ) and a.hand == b.hand:
                continue
            if source == "history" and (
                not a.comparison or not b.comparison or a.comparison == b.comparison
            ):
                continue
            rows.append((a, b))
    return rows


def sample(rows, rng, source):
    cells = defaultdict(list)
    for r in rows:
        cells[r.label].append(r)
    for v in cells.values():
        v.sort(key=lambda r: r.address)
    labels = sorted(cells)

    # A few historical labels are very common. Only need identify
    # repeatability now. Sample pairs lazily to bound memory per label.
    def usable(v):
        if len(v) < 2:
            return False
        left = v[0]
        if source in ("stust", "clay") and len({z.hand for z in v}) < 2:
            return False
        if source == "history" and len({z.comparison for z in v if z.comparison}) < 2:
            return False
        if len({z.image for z in v}) < 2:
            return False
        if source in ("bei", "tie"):
            return bool(alternatives(v, source))
        return any(alternatives([left, y], source) for y in v[1:]) or any(
            alternatives([x, y], source) for x in v for y in v
        )

    keys = [name for name in labels if usable(cells[name])]
    writers = set()
    target = 8 if source.startswith("alphabet/") else 256 if source == "stust" else 64
    free = keys.copy()
    rng.shuffle(free)
    tables = []
    collisions = 0
    for t in range(target):
        if source.startswith("alphabet/"):
            free = keys.copy()
            rng.shuffle(free)
        if len(free) < N:
            break
        chosen = []
        avoided = set()
        while free and len(chosen) < N:
            k = free.pop()
            options = cells[k]
            if len(options) > 64:
                candidates = [v for v in options if v.image not in avoided]
                rng.shuffle(candidates)
                pair = next(
                    ((a, b) for a in candidates for b in candidates if alternatives([a, b], source)),
                    None,
                )
            else:
                pairs = [
                    p for p in alternatives(options, source) if all(v.image not in avoided for v in p)
                ]
                pair = pairs[int(rng.integers(len(pairs)))] if pairs else None
            if pair is None:
                collisions += 1
                continue
            chosen.append(pair)
            avoided.update(m.image for m in pair)
        if len(chosen) != N:
            break
        blocked = {a.label for a, b in chosen}
        # Uniformly permute non-key images. Do not require labels to differ
        # among the eight values, but forbid repeated physical drawings.
        values = []
        for i in rng.permutation(len(rows)):
            v = rows[i]
            if v.label not in blocked and v.image not in avoided:
                values.append(v)
                avoided.add(v.image)
                if len(values) == N:
                    break
        assert len(values) == N and len(avoided) == 3 * N and len(blocked) == N
        table = []
        for (a, b), c in zip(chosen, values, strict=True):
            assert a.source == b.source == c.source == source and a.label == b.label
            writers.add(b.hand)
            table.append((a, b, c))
        tables.append(table)
    used = [v for table in tables for triple in table for v in triple]
    return tables, dict(
        requested=target,
        tables=len(tables),
        eligible=len(keys),
        classes=len(cells),
        available=len(rows),
        distinct_images=len({x.image for x in used}),
        sampled_classes=len({x.label for x in used}),
        sampled_keys=len({a.label for t in tables for a, b, c in t}),
        query_hands=len(writers) if writers != {""} else None,
        collisions=collisions,
    )


def condition(rows, i, view):
    if view not in CHANGES or len(rows) != 8 or not 0 <= i < 8:
        raise ValueError("Unknown intervention")
    keys, queries, values = [list(seq) for seq in zip(*rows, strict=True)]
    if view == "shift":
        values = values[-1:] + values[:-1]
    pairs = list(zip(keys, values, strict=True))
    if view == "rotate":
        pairs = pairs[-3:] + pairs[:-3]
    return pairs, keys[i] if view == "exact" else queries[i], values[i]


def drawings(result):
    if not __debug__ or sha(writing.RESULT) != result:
        raise ValueError("Need the prior assessment")
    meta, _ = images.check_label_free(IMAGES)
    for row, pic in zip(load_rows(writing.ARCHIVE, read(writing.RESULT)["ledger"]), meta, strict=True):
        assert pic["i"] == row["i"] and pic["source"] == row["source"] and row["corpus"] == pic["corpus"]
        if row["clean"]:
            yield Recording(
                row["i"],
                row["corpus"],
                row["label"],
                row["writer"],
                tuple(pic["size"]),
                pic["rgba"],
                pic["shape"],
            )


def original(alphabets):
    ref = omni.verify(alphabets)
    with ZipFile(omni.FILE) as z:
        for i, (a, c, m, rawhash, digest) in enumerate(ref):
            raw = z.read(m)
            pixels = omni.kit.raster(raw)
            assert omni.kit.identity(raw) == rawhash and omni.kit.identity(pixels.tobytes()) == digest
            yield 100000 + i, "alphabet/" + a, c, "", Image.fromarray(pixels)
    addresses = clay.ROOT / "test.annotations.json"
    assert clay.sha(addresses.read_bytes()) == read(clay.SOURCES)["selected"]["test"]["annotation_sha"]
    config = read(addresses)
    i = 200000
    visited = set()
    for n, image in clay.pictures("test", CLAY):
        visited.add(n)
        for obj in config[n]["boxes"]:
            yield i, "clay", str(obj["label"]), n, image.crop(tuple(obj["box"]))
            i += 1
    assert len(visited) == 30


def held(sha_alphabets):
    for index, source, label, writer, image in original(sha_alphabets):
        blob = image.convert("RGBA").tobytes()
        yield Recording(index, source, label, writer, image.size, hash_bytes(blob), None)


def save_pictures(members, alphabets):
    locations = {}

    def store(addr, body, registry):
        if addr not in members:
            return
        r = members[addr]
        pixels = body.convert("RGBA").tobytes()
        assert r.size == body.size and r.rgba == hash_bytes(pixels) and addr not in locations
        locations[addr] = dict(address=addr, size=body.size, rgba=r.rgba, offset=registry.tell())
        registry.write(pixels)

    with PIXELS.open("xb") as payload:
        for i, (corpus, _, _, p, _) in enumerate(images.recordings()):
            if i in members:
                assert members[i].source == corpus
                store(i, p, payload)
        for i, s, _, _, p in original(alphabets):
            if i in members:
                assert members[i].source == s
                store(i, p, payload)
    assert set(locations) == set(members)
    return save_rows(SHAPES, locations.values())


def specifications(groups, rng):
    meta = []
    answers = []
    targets = []
    reports = {}
    members = {}
    for name in sorted(groups):
        tables, reports[name] = sample(groups[name], rng, name)
        print(name, reports[name]["eligible"], len(tables), flush=True)
        for table in tables:
            t = len(meta)
            cohort = "alphabet" if name.startswith("alphabet/") else name
            ids = [[x.address for x in tr] for tr in table]
            meta.append(dict(table=t, name=name, cohort=cohort, rows=ids))
            for tr in table:
                for item in tr:
                    members[item.address] = item
            for i, (a, b, c) in enumerate(table):
                serial = t * N + i
                for view in CHANGES:
                    rows, q, v = condition(ids, i, view)
                    k = len(answers)
                    answers.append(
                        dict(id=k, pairs=rows, query=q, language=serial % 2, variant=serial // 2 % 6)
                    )
                    targets.append(
                        dict(
                            id=k,
                            table=t,
                            row=i,
                            view=view,
                            cohort=cohort,
                            source=name,
                            expected=v,
                            key=a.address,
                            hand=b.hand,
                            query=b.address,
                        )
                    )
    return members, reports, meta, answers, targets


def source(pin):
    if sha(SOURCE) != pin or not __debug__:
        raise ValueError("Need source receipt")
    d = read(SOURCE)
    assert sha(PIXELS) == d["ink"] and sha(SHAPES) == d["descriptions"] and sha(CASES) == d["prompts"]
    assert d["code"] == {p: sha(p) for p in PROGRAMS}
    assert sha(GOLD) == d["key"] and sha(TABLES) == d["tables"]
    return d


def main(fit, alphabets, result):
    root = cpu()
    start = time.perf_counter()
    assert not SOURCE.exists() and not any(f.exists() for f in (PIXELS, CASES, TABLES, GOLD, SHAPES))
    attest(fit)
    groups = defaultdict(list)
    for r in drawings(result):
        groups[r.source].append(r)
    for r in held(alphabets):
        groups[r.source].append(r)
    assert len(groups) == 25
    members, reports, meta, inputs, gold = specifications(groups, np.random.default_rng(SEED))
    assert (
        reports["stust"]["tables"] >= 128
        and sum(d["tables"] == 8 for s, d in reports.items() if s.startswith("alphabet/")) >= 16
    )
    prompts = save_rows(CASES, inputs)
    key = save_rows(GOLD, gold)
    tables = save_rows(TABLES, meta)
    descriptions = save_pictures(members, alphabets)
    write(
        SOURCE,
        dict(
            seed=SEED,
            fit=fit,
            alphabets=alphabets,
            clay=CLAY,
            prior=result,
            code={p: sha(p) for p in PROGRAMS},
            cases=len(inputs),
            paired_questions=len(gold) // 4,
            recordings=len(members),
            sources=reports,
            prompts=prompts,
            key=key,
            tables=tables,
            ink=sha(PIXELS),
            descriptions=descriptions,
            resources=receipt(root, start),
        ),
    )
    source(sha(SOURCE))
    print(sha(SOURCE))


if __name__ == "__main__":
    main(*sys.argv[1:])
