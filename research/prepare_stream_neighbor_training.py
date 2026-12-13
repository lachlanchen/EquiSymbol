"""Crop the learning pages once and freeze all 32,768 sets of three prompts."""

from __future__ import annotations
from collections import Counter
import sys
import time

import numpy as np
from radial.stream_atlas import luminance, normalize
from radial.stream_brush import tile
from radial.stream_folio import Folio, Glyph
from radial.stream_neighbor import packet
from radial.stream_local_words import lexicon
from research.stream_neighbor_questions import line, sample, TRAIN, EXTERNAL
from research import stream_neighbor_sources as sources
from research.stream_mixed_material import language
from research.stream_neighbor_sources import ROOT, PUB, sha, write, read, cpu, receipt, material

ENROLLMENT = "ae07e4fc92a6260ef8391a21f74c95752aba6802e51a96ef7eca580bcfce395d"
PLAN = "e4a28500048959989cde23c3e5c7c7ae1cddd00d3864ed6729cd1b38e34c20e3"
SEED = 841501
BATCH = 8
UPDATES = 4096
BANK = ROOT / "learning.u8"
SCHEDULE = ROOT / "schedule.npy"
OBS = ROOT / "cards.json"
READY = PUB / "training.json"
FILES = (
    "research/stream_neighbor_sources.py",
    "research/prepare_stream_neighbor_training.py",
    "research/stream_neighbor_questions.py",
    "radial/stream_neighbor.py",
    "radial/stream_atlas.py",
    "radial/stream_brush.py",
    "radial/stream_local_words.py",
    "radial/stream_codec.py",
    "radial/stream_tape.py",
    "radial/stream_folio.py",
    "research/stream_mixed_material.py",
)


def clip(box, size, rng):
    x, y, r, b = box
    dx, dy = int(0.07 * (r - x)), int(0.07 * (b - y))

    def edge(v, limit, side):
        return max(0, min(limit, v + int(rng.integers(-side, side + 1))))

    return edge(x, size[0], dx), edge(y, size[1], dy), edge(r, size[0], dx), edge(b, size[1], dy)


def planes(c):
    a = normalize(luminance(c))
    b = tile(c.original())
    return np.stack([a, np.zeros_like(a) if b is None else b])


def prepare(pages, rng, joint):
    group = {p["id"]: p for p in pages}
    data = {}
    memo = {}
    keys = []
    stats = Counter()
    traces = {}
    with BANK.open("xb") as f:
        for part in ("train", "dev"):
            for v, blob, _ in material.examples(sources.INVENTORY, part):
                image = material.open_page(blob)
                page = group[v["row"]]
                assert page["source"] == v["source"] and page["split"] == part
                cards = []
                for altered in range(1 + (part == "train")):
                    cells = []
                    addresses = []
                    for c in page["cells"]:
                        box = c["box"]
                        if altered:
                            rect = clip(box, image.size, rng)
                            stats["changed"] += int(tuple(box) != rect)
                        else:
                            rect = box
                        region = image.crop(rect)
                        code = material.fingerprint(region)
                        assert altered or code == c["sha"]
                        g = Glyph.from_image(region)
                        assert joint.known(g) is None
                        if code not in memo:
                            memo[code] = len(memo)
                            fields = planes(g)
                            assert fields.shape == (2, 48, 48) and fields.dtype == np.uint8
                            stats["blank_base"] += int(not fields[0].any())
                            stats["blank_brush"] += int(not fields[1].any())
                            f.write(fields.tobytes())
                        cells.append(g)
                        addresses.append(memo[code])
                    assert len(addresses) == len(set(addresses))
                    cards.append(addresses)
                    if not altered and page["pairs"] and part not in traces:
                        traces[part] = (page, cells)
                data[str(page["id"])] = cards
                for r in page["pairs"]:
                    keys.append(dict(page=page["id"], j=r["pos"], donor=r["donor"], part=part))
    assert len(data) == len(pages)
    assert BANK.stat().st_size == len(memo) * 2 * 48 * 48
    # Independently go via the actual transport on every training and evaluation
    # wording, including a donor not pictured on this page.
    routed = 0
    for part, (page, cells) in traces.items():
        row = page["pairs"][0]
        other, j = row["donor"]
        donor = None
        for v, blob, _ in material.examples(sources.INVENTORY, part):
            if v["row"] == other:
                donor = Glyph.from_image(material.open_page(blob).crop(group[other]["cells"][j]["box"]))
                break
        assert donor is not None
        pic = Folio(tuple(cells))
        for test in (False, True):
            for zh, names in enumerate(EXTERNAL if test else TRAIN):
                for variant in range(len(names)):
                    for role in range(3):
                        question = line(0, zh, variant, role, test=test).render(
                            joint.alphabet.spelling, lambda _: donor
                        )
                        physical, archive, _ = packet(joint, pic, question)
                        expected = sample(
                            joint.alphabet.encode,
                            list(range(len(cells))),
                            len(cells),
                            zh,
                            variant,
                            role,
                            test=test,
                        )
                        assert physical == expected and len(archive) == len(cells) + 1
                        assert archive.cells[-1].rgba == donor.rgba
                        routed += 1
    return dict(pages=data, keys=keys, images=len(memo), transport=routed, stats=stats)


def bind(spec, triple, lookup, *, targets):
    key, alt, same, zh, variant = map(int, triple)
    row = spec["keys"][key]
    page = spec["pages"][str(row["page"])][alt]
    other, j = row["donor"]
    q = page[row["j"]] if same else spec["pages"][str(other)][0][j]
    assert same or q not in page
    return [
        sample(
            lookup, page, q, zh, variant, role, target=(page[row["j"] - 1 + role] if targets else None)
        )
        for role in range(3)
    ]


def draw(spec, g):
    groups = {}
    training = []
    val = []
    for i, p in enumerate(spec["keys"]):
        if p["part"] == "dev":
            val.append([i, 0, 0, i % 2, (i // 2) % len(TRAIN[0])])
        else:
            assert p["part"] == "train"
            groups.setdefault(p["page"], []).append(i)
            training.append(i)
    assert len(training) == 8785 and len(val) == 200
    samples = []
    with_new = 0
    for row in g.choice(training, size=UPDATES * BATCH):
        i = int(row)
        kind = int(g.integers(8))
        p = spec["keys"][i]["page"]
        if kind == 1 and len(groups[p]) >= 2:
            j = int(g.integers(len(groups[p]) - 1))
            i = groups[p][j] if i != groups[p][j] else groups[p][-1]
            with_new += 1
        samples.append(
            [i, int(g.integers(2)), int(kind == 0), int(g.integers(2)), int(g.integers(len(TRAIN[0])))]
        )
    spec.update(dev=val, replaced=with_new)
    widths = np.array([len(spec["pages"][str(spec["keys"][i[0]]["page"])][0]) for i in samples])
    order = np.argsort(widths, kind="stable").reshape(UPDATES, BATCH)
    return np.asarray(samples, dtype="<i4")[order[g.permutation(UPDATES)]]


def signatures():
    return {p: sha(p) for p in FILES}


def attest(pin):
    if not __debug__ or sha(READY) != pin:
        raise ValueError("Expected a signed schedule")
    r = read(READY)
    assert (
        r["enrollment"] == ENROLLMENT and r["plan"] == PLAN == sha(PUB / "plan.md") and r["seed"] == SEED
    )
    assert r["bindings"] == signatures() and r["private"] == {
        p.name: sha(p) for p in (OBS, SCHEDULE, BANK)
    }
    assert sources.enrollment(ENROLLMENT)["eligible"]
    spec = read(OBS)
    order = np.load(SCHEDULE, allow_pickle=False)
    assert order.shape == (UPDATES, BATCH, 5) and len(spec["dev"]) == 200
    assert BANK.stat().st_size == spec["images"] * 2 * 48 * 48
    return spec, order


def main(plan):
    cg = cpu()
    start = time.perf_counter()
    assert plan == PLAN == sha(PUB / "plan.md") and sources.enrollment(ENROLLMENT)["eligible"]
    assert not any(p.exists() for p in (OBS, SCHEDULE, BANK, READY))
    pins = signatures()
    g = np.random.default_rng(SEED)
    pages = sources.load(ENROLLMENT)
    codec, joint = language()
    mapping = lexicon(codec)
    spec = prepare(pages, g, joint)
    print("photos", spec["images"], spec["transport"], spec["stats"], flush=True)
    order = draw(spec, g)
    widths = []
    steps = 0
    for e in order:
        for row in e:
            items = bind(spec, row, mapping, targets=True)
            assert len({b.target for b in items}) == 3 and len({b.objects for b in items}) == 1
            widths.extend([b.length for b in items])
            steps += sum(b.length for b in items)
    print("actual positions", steps, flush=True)
    np.save(SCHEDULE, order, allow_pickle=False)
    write(OBS, spec)
    assert pins == signatures() and time.perf_counter() - start < 3600
    write(
        READY,
        dict(
            plan=PLAN,
            enrollment=ENROLLMENT,
            bindings=pins,
            private={p.name: sha(p) for p in (OBS, SCHEDULE, BANK)},
            updates=UPDATES,
            triples=UPDATES * BATCH,
            questions=len(widths),
            targets=len(widths) * 2,
            positions=steps,
            width=max(widths),
            replaced=spec["replaced"],
            same=int(order[:, :, 2].sum()),
            perturbed=int(order[:, :, 1].sum()),
            training_keys=len(set(order[:, :, 0].ravel())),
            valid=len(spec["dev"]) * 3,
            images=spec["images"],
            transport=spec["transport"],
            stats=spec["stats"],
            seed=SEED,
            cost=receipt(cg, start),
        ),
    )
    attest(sha(READY))
    print(sha(READY), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
