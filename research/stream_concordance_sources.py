"""A label-free query and page channel for visual concordance, with separate reference sets."""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np
from radial.stream_manuscript import Manuscript
from radial.stream_folio import Folio
from radial.stream_visible import INDEX, PIN, Impressions
from radial.stream_page_writer import EYE, POLICY
from research import stream_neighbor_sources as old
from research import prepare_stream_neighbor_training as fit
from research import register_stream_neighbor as panel
from research import stream_manuscript_order as order
from research.stream_neighbor_sources import material, read, write, sha, cpu, receipt
from research.stream_exam_kit import load_rows, save_rows

PUB = material.PUB / "concordance"
ROOT = material.ROOT / "concordance"
PLAN = PUB / "sources.md"
RULE = "f901c079100862bdccea8906b169b763d6bcc8d82e1408669ce4dd28ed585fd0"
FIRST = "dc001036781259c3cfd2cf5befeeb190919ac369ee4c3b7807d5fdac6463469f"
LEARNING = "05a8e5d34edd06431edf19b7cb66f7c61c704723a1359a3c98bdabdcd9f26855"
VERIFIED = "37bfdb416771ac492c10777c4caef8521f0e2c9c7d077fd2f5d26c6cee43296c"
REC = PUB / "reservation.json"
KINDS = ("absent", "unique", "many")
MODES = ("other", "print")
SPLITS = ("train", "dev", "test")


def file(part, name):
    if part not in SPLITS:
        raise ValueError(part)
    return ROOT / part / name


def sources():
    return {
        path: sha(path)
        for path in (
            "research/stream_concordance_sources.py",
            "research/register_stream_neighbor.py",
            "research/prepare_stream_neighbor_training.py",
            "research/stream_neighbor_sources.py",
            "research/stream_manuscript_order.py",
            "radial/stream_outlines.py",
            "radial/stream_visible.py",
            "radial/stream_page_writer.py",
            "radial/stream_manuscript.py",
            "radial/stream_folio.py",
        )
    }


def pins():
    assert __debug__ and sha(PLAN) == RULE and sha(panel.SEAL) == FIRST and sha(fit.READY) == LEARNING
    assert sha(panel.verification.VERIFY) == VERIFIED and sha(INDEX) == PIN
    assert sha(material.PUB / "choice.json") == POLICY
    assert sha(material.ROOT / "step-3072.safetensors") == EYE
    return dict(
        plan=RULE,
        previous=FIRST,
        views=LEARNING,
        geometry=VERIFIED,
        font=PIN,
        policy=POLICY,
        eye=EYE,
        code=sources(),
    )


def check(part, pin):
    if not pin or not __debug__ or sha(REC) != pin or part not in SPLITS:
        raise ValueError("Require a complete fixed source roster")
    r = read(REC)
    assert r["bindings"] == pins() and r["eligible"]
    spec = r["splits"][part]
    for name, v in spec["files"].items():
        assert sha(file(part, name)) == v
    return spec


def records(part, spec, name):
    name += ".jsonl.gz"
    return list(load_rows(file(part, name), spec["files"][name]))


def bank(part, spec):
    return np.memmap(file(part, "planes.u8"), dtype=np.uint8, mode="c", shape=(spec["size"], 2, 48, 48))


class Shelf:
    def __init__(self, stream, eye):
        self.stream = stream
        self.eye = eye
        self.index = {}
        self.labels = {}

    def put(self, digest, create):
        if digest not in self.index:
            z = create()
            assert z.shape == (2, 48, 48) and z.dtype == np.uint8
            self.index[digest] = len(self.index)
            self.stream.write(z.tobytes())
        return self.index[digest]

    def put_cell(self, g):
        return self.put(g.digest, lambda: fit.planes(g))

    def printed(self, label):
        if label not in self.labels:
            g = self.eye.isolated(label)
            self.labels[label] = (self.put_cell(g), len(self.eye.matches(g))) if g else (None, 0)
        return self.labels[label]


def pack(part, memo, summary, rows):
    fp = file(part, "planes.u8")
    assert len(memo.index) * 2 * 48 * 48 == fp.stat().st_size
    files = {fp.name: sha(fp)}
    for name, items in rows.items():
        f = file(part, name + ".jsonl.gz")
        files[f.name] = save_rows(f, items)
    z = dict(size=len(memo.index), counts=summary, files=files)
    print(part, z, flush=True)
    return z


def training(work, spec, eye):
    raw = np.memmap(fit.BANK, dtype=np.uint8, mode="r", shape=(spec["images"], 2, 48, 48))
    out = []
    types = Counter()
    works = set()
    seen = set()
    all_train = set()
    with file("train", "planes.u8").open("xb") as f:
        memo = Shelf(f, eye)
        for p in work:
            if p["split"] != "train":
                continue
            n = p["id"]
            base, jitter = spec["pages"][str(n)]
            labels = []
            first = []
            second = []
            printed = []
            for c, i, k in zip(p["cells"], base, jitter, strict=True):
                label = c["scalar"]
                seen.add(c["sha"])
                all_train.update((i, k))
                if label:
                    types[label] += 1
                    works.add(p["group"])
                labels.append(label)
                first.append(memo.put(i, lambda: raw[i]))
                second.append(memo.put(k, lambda: raw[k]))
                printed.append(memo.printed(label)[0] if label else None)
            out.append(
                dict(id=n, group=p["group"], labels=labels, base=first, jitter=second, print=printed)
            )
    assert len(out) == 197
    report = dict(
        pages=len(out),
        groups=len(works),
        types=len(types),
        occurrences=sum(types.values()),
        repeated=sum(n >= 2 for n in types.values()),
        drawable=sum(i is not None for i, _ in memo.labels.values()),
        original_pixels=len(seen),
        views=len(all_train),
    )
    return pack("train", memo, report, {"pages": out}), seen


def build_dev(work, memo):
    det = Manuscript.load(
        material.ROOT / "step-3072.safetensors",
        EYE,
        read(material.PUB / "choice.json")["policy"]["adapted"],
    )
    by_id = {p["id"]: p for p in work if p["split"] == "dev"}
    for m, blob, _ in material.examples(old.INVENTORY, "dev"):
        p = by_id[m["row"]]
        page = material.open_page(blob)
        assert p["source"] == m["source"] and material.fingerprint(page) == m["rgba"]
        scan = det(page)
        ids = [memo.put_cell(g) for g in scan.glyphs.cells]
        pairing = order.measure([c["box"] for c in p["cells"]], [mark.rect for mark in scan.boxes])
        yield dict(
            p,
            relation=pairing["chain"],
            automatic=ids,
            automatic_hash=scan.glyphs.fingerprint,
            auto_ink=[g.digest for g in scan.glyphs.cells],
            rects=[b.rect for b in scan.boxes],
        )


def build_test(cfg, memo):
    pages = load_rows(panel.PAGES, cfg["private"][panel.PAGES.name])
    with panel.pictures() as get:
        for p in pages:
            assert p["split"] == "test"
            auto = Folio(tuple(get(j) for j in p["automatic"]))
            assert auto.fingerprint == p["automatic_hash"]
            assert [get(j).digest for j in p["reference"]] == [c["sha"] for c in p["cells"]]
            ids = [memo.put_cell(g) for g in auto.cells]
            yield dict(p, automatic=ids, auto_ink=[g.digest for g in auto.cells])


def indicators(pages):
    pools = defaultdict(lambda: defaultdict(list))
    for p in pages:
        for j, c in enumerate(p["cells"]):
            if c["scalar"]:
                pools[p["group"]][c["scalar"]].append(
                    (old.rank("donor", p["source"], c["offset"]), p["id"], j, c["sha"])
                )
    for available in pools.values():
        for v in available.values():
            v.sort()
    return pools


def targets(target, choices, seen, counters):
    pool = defaultdict(list)
    skip = set()
    present = defaultdict(list)
    for i, c in enumerate(target["cells"]):
        if c["scalar"]:
            present[c["scalar"]].append(i)
        else:
            skip.add(c["raw"])
    origin = {c["sha"] for c in target["cells"]}
    for label, all_sources in choices.items():
        if label in skip:
            counters["uncertain"] += 1
            continue
        other = next(
            (record for record in all_sources if record[1] != target["id"] and record[3] not in origin),
            None,
        )
        if other is None:
            continue
        hits = present.get(label, [])
        if other[3] in seen or any(target["cells"][i]["sha"] in seen for i in hits):
            counters["training_overlap"] += 1
            continue
        rank = material.address("folio-search/841701/" + target["source"] + "/" + label)
        pool[KINDS[min(2, len(hits))]].append((rank, label, hits, list(other[1:3])))
    for mode in KINDS:
        items = sorted(pool[mode])
        counters["available_" + mode] += len(items)
        for row in items[:8]:
            yield (mode, *row)


def cases(pages, memo, alphabet, seen):
    pools = indicators(pages)
    index = {p["id"]: p for p in pages}
    surface = []
    gold = []
    count = Counter()
    groups = defaultdict(set)
    items = []
    for target in pages:
        n = target["id"]
        engine = target["automatic"]
        items.append(dict(id=n, images=engine, pixels=target["auto_ink"], hash=target["automatic_hash"]))
        alignment = dict(target["relation"])
        before = {z["pos"] for z in target["pairs"]}
        for kind, rank, label, ans, (src, offset) in targets(
            target, pools[target["group"]], seen, count
        ):
            assert len(ans) == 0 if kind == "absent" else len(ans) > 0
            donor = index[src]
            loc = dict(donor["relation"]).get(offset)
            press, aliases = memo.printed(label)
            other = donor["automatic"][loc] if loc is not None else None
            q = len(surface)
            surface.append(dict(id=q, page=n, donor=src, location=loc, other=other, print=press))
            gold.append(
                dict(
                    id=q,
                    page=n,
                    group=target["group"],
                    relation=kind,
                    rank=rank,
                    term=label,
                    other=src,
                    offset=offset,
                    answers=ans,
                    ordered=[alignment.get(i) for i in ans],
                    outside=label not in alphabet,
                    ext=ord(label) > 65535,
                    aliases=aliases,
                    earlier=bool(set(ans) & before),
                )
            )
            count.update(
                {
                    kind: 1,
                    "outside": label not in alphabet,
                    "supplementary": ord(label) > 65535,
                    "unique_in_prior": bool(set(ans) & before),
                    "no_donor": loc is None,
                    "unrenderable": press is None,
                    "aliased": aliases > 1,
                    "answers": len(ans),
                    "undetected_answers": sum(i not in alignment for i in ans),
                    "identical_auto_ink": other in engine if other is not None else False,
                }
            )
            groups[kind].add(target["group"])
    report = dict(
        pages=len(pages), groups={k: len(v) for k, v in groups.items()}, cases=len(surface), **count
    )
    return report, dict(queries=surface, keys=gold, inputs=items, annotations=pages)


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert pin == RULE and not REC.exists() and __debug__
    bindings = pins()
    eye = Impressions.load(INDEX, PIN)
    previous = panel.verify(FIRST)
    alphabet = old.verified()
    work = old.load(fit.ENROLLMENT)
    spec, _ = fit.attest(LEARNING)
    for part in SPLITS:
        (ROOT / part).mkdir(parents=True, exist_ok=True)
    reports = {}
    reports["train"], seen = training(work, spec, eye)
    for part in ("dev", "test"):
        with file(part, "planes.u8").open("xb") as stream:
            memo = Shelf(stream, eye)
            pages = list(build_dev(work, memo) if part == "dev" else build_test(previous, memo))
            assert len(pages) == (25 if part == "dev" else 112)
            report, rows = cases(pages, memo, alphabet, seen)
        reports[part] = pack(part, memo, report, rows)
    a, b, d = [reports[k]["counts"] for k in SPLITS]
    passed = (
        a["repeated"] >= 300
        and a["drawable"] >= 100
        and a["groups"] >= 4
        and all(b.get(k, 0) >= 20 and d.get(k, 0) >= 100 and d["groups"].get(k, 0) >= 3 for k in KINDS)
    )
    assert pins() == bindings
    write(REC, dict(bindings=bindings, splits=reports, eligible=passed, cost=receipt(cg, start)))
    print(sha(REC), passed, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
