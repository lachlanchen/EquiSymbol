"""Bind training pictures to physical answer directions. No held references here."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch

from radial.ilm import ink, orient, paired
from research import enroll_stream_parallel as z, ilm_pair_pages as paper
from research.ilm_biography_data import check, sha, write, read
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/jepa/roles/")
LOCAL = Path(".local/stream-v1/jepa/roles/")
PLAN = PUBLIC / "protocol.md"
FORMS = PUBLIC / "questions.json"
SOURCE = PUBLIC / "training.json"
PACK = LOCAL / "training.npz"
WEIGHT = Path("models/glyph-stream/pairs/independent.safetensors")
STREAMS = "59d2968065df15850124da5203b4ecb428a8b01fc0ed20a6501326817da791cd"
MIX = "49736910de494f51ca14a14351a9869f69b2fa2898baeb9a4ea5f9e5ec68677c"
SEEDS = (606311, 606312, 606313)
ARMS = ("matched", "permuted")
NAMES = ("squad", "cmrc", "drcd", "book")
FIELDS = ("images", "keys", "sizes", "delta", "source", "scale")


def bindings():
    want = {
        WEIGHT: "7a4f31ab5dde1b994dc6f78b42c8005763ade49c2e097549c2c2220c9cd61703",
        PLAN: "d1a829dff19195f247d6ab78cc93caa3d245d6ac09ae3d30b93fd2f57b629b04",
        FORMS: "db0c168df3c9382ab9d755e9dca9eebe5dc6d8db829323f5f39c49217a221503",
        paper.READY: STREAMS,
        z.REPORT: MIX,
        z.material.DOC: z.SOURCE,
    }
    for path, key in want.items():
        check(sha(path) == key, str(path))
    bound = list(want) + [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (ink, orient, paired, paired.point, paired.relation, z, z.old, paper)
        ),
    ]
    return {str(p): sha(p) for p in bound}


def counts(c):
    return {s: int((c == j).sum()) for j, s in enumerate(NAMES)}


def rank(x):
    # Exponential entropy of singular values after centering.
    y = np.asarray(x, dtype=np.float64)
    y = y - y.mean(0)
    s = np.linalg.eigvalsh(y.T @ y).clip(min=0) ** 0.5
    if not s.sum():
        return 0.0
    p = s[s > 0] / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def map_keys(images, codes):
    rows = []
    for a in images:
        raw = a.tobytes()
        rows.append(codes.setdefault(raw, len(codes) + 1))
    return np.array(rows, np.int32)


def first(para, sites):
    if not len(sites):
        raise ValueError("No supervision")
    strips = []
    for n in sites:
        i, k = divmod(int(n), 96)
        if i < 0 or i + k + 1 > len(para):
            raise ValueError("Incomplete span")
        strips.append(para[i : i + k + 1])
    if not all(np.array_equal(s, strips[0]) for s in strips):
        raise ValueError("Different ink at an alternative")
    return strips[0]


def average(x, ok):
    return x[ok].mean(0, dtype=np.float64) if ok.any() else np.zeros(orient.WIDTH)


class Set:
    def __init__(self, eye):
        self.eye = eye
        self.codes = {}
        self.records = []
        self.notes = Counter()

    def insert(self, q, d, s):
        check(len(q) > 0 and q.min() >= 1 and np.isfinite(d).all(), "complete question")
        self.records.append((q, d, NAMES.index(s)))
        self.notes[s + "_question"] += len(q)
        self.notes[s + "_zero"] += int(not np.any(d))

    def start(self, palette):
        pixels = np.asarray([ink.measure(g)[:256] for g in palette], np.uint8)
        keys = np.r_[np.int32(0), map_keys(pixels, self.codes)]
        h, v = orient.features(self.eye, torch.from_numpy(pixels))
        self.lookup = keys, np.concatenate([np.zeros((1, 64)), h.numpy()]), np.r_[False, v.numpy()]

    def extra(self, q, p, sites, s):
        keys, h, v = self.lookup
        q = np.array(q, np.int32)
        p = np.array(p, np.int32)
        check(p.min() >= 1 and q.min() >= 1, "positive cells")
        a = first(p, sites)
        d = average(h[a], v[a]) - average(h[p], v[p])
        self.insert(keys[q], d, s)
        self.notes[s + "_answer"] += len(a)
        self.notes[s + "_page"] += len(p)
        self.notes[s + "_alternatives"] += len(sites) - 1

    def teaching(self):
        old = z.old
        z.material.verify(z.SOURCE)
        doc = z.closed(MIX)
        old.signed(read(z.material.DOC)["bindings"]["source"])
        rows, cells = old.rows()
        raw = np.fromfile(old.DIR / "positions", "<u4")
        self.start(old.images())
        for r in rows[rows["task"] == 0]:
            i, j, n, y, m = (int(r[k]) for k in ("keys", "start", "question", "page", "count"))
            self.extra(cells[i : i + n], cells[i + n : i + n + y], raw[j : j + m], "squad")
        check(len(self.records) == 57820, "all English")
        print("English", len(self.records), flush=True)
        self.start(z.restore(doc, "training"))
        for r in z.rows(doc, "training"):
            self.extra(r["question"], r["original"], r["sites"], r["corpus"].lower())
        print("with Chinese", len(self.records), flush=True)

    def papers(self):
        _, pages = paper.load(STREAMS, "fit")
        for j, p in enumerate(pages):
            self.notes["pages"] += 1
            self.notes["people"] += len(p["subjects"])
            if not p["file"]:
                self.notes["unavailable_pages"] += 1
                continue
            item, _ = paper.stored(p["page"], p["file"], training=True)
            h, ok = orient.features(self.eye, torch.from_numpy(item.page))
            for i, question in enumerate(p["queries"]):
                sites = item.labels[i].tolist()
                if question["view"] != "present" or min(sites) < 0:
                    continue
                if i % 4 == 0:
                    check(sites == item.labels[i + 1].tolist()[::-1], "symmetric targets")
                    self.notes["directions"] += 1
                    if question["form"] == 0:
                        self.notes["admitted"] += 1
                d = orient.mean_at(h, ok, sites[0]) - orient.mean_at(h, ok, sites[1])
                q = map_keys(item.prompts[i, : item.sizes[i], :256], self.codes)
                self.insert(q, d.numpy(), "book")
            if (j + 1) % 200 == 0:
                print("book", j + 1, len(self.records), flush=True)
        check(self.notes["people"] == 1385 and self.notes["admitted"] == 1211, "enrollment")

    def arrays(self):
        images = np.frombuffer(bytes(256) + b"".join(self.codes), np.uint8).reshape(-1, 256)
        q, d, c = zip(*self.records)
        delta = np.asarray(d, np.float64)
        sizes = np.asarray([len(a) for a in q], np.int32)
        keys = np.concatenate(q)
        source = np.asarray(c, np.uint8)
        scale = orient.transform(delta).numpy()
        return dict(images=images, keys=keys, sizes=sizes, delta=delta, source=source, scale=scale)


def signed(key):
    check(sha(SOURCE) == key, "training seal")
    r = read(SOURCE)
    check(sha(PACK) == r["file"] and bindings() == r["bindings"], "training closure")
    return r


@torch.inference_mode()
def run(pin):
    start = perf_counter()
    root = cpu()
    check(__debug__ and sha(PLAN) == pin and not SOURCE.exists(), "training only")
    bindings_before = bindings()
    course = Set(paired.Reader.load(WEIGHT, bindings_before[str(WEIGHT)]).model.visual)
    course.teaching()
    course.papers()
    arr = course.arrays()
    group = arr["source"]
    check(counts(group)["book"] == 1211 * 8 * 2, "all admitted pairs")
    visible = arr["images"]
    check(arr["keys"].min() > 0 and arr["keys"].max() < len(visible), "question support")
    unit = orient.target(torch.from_numpy(arr["delta"]), torch.from_numpy(arr["scale"])).numpy()
    ranks = {n: rank(unit[group == j]) for j, n in enumerate(NAMES)}
    check(bindings_before == bindings(), "same sources")
    LOCAL.mkdir(parents=True, exist_ok=True)
    with PACK.open("xb") as f:
        np.savez(f, **arr)
    with np.load(PACK, allow_pickle=False) as f:
        check(
            list(f) == list(FIELDS) and all(np.array_equal(f[k], v) for k, v in arr.items()),
            "training tensors",
        )
    info = dict(
        bindings=bindings_before,
        details=course.notes,
        counts=counts(group),
        n=len(group),
        file=sha(PACK),
        width=int(arr["sizes"].max()),
        cells=len(visible) - 1,
        ranks=ranks,
        cost=receipt(root, start),
    )
    write(SOURCE, info)
    print(sha(SOURCE), info["counts"], info["ranks"], info["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
