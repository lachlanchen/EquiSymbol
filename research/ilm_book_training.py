"""Full-leaf teaching with strict exclusion of all assessment rows."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import torch

from radial.ilm.point import Field, Request
from radial.ilm.ink import MAX_KEY, MAX_SPAN, SIZE
from radial.ilm import point_learning as teach
from research.ilm_book_inputs import (
    PLAN,
    LEDGER,
    INNER,
    PREPARE,
    HOME,
    CACHE,
    read,
    sha,
    commit,
    pinned,
    check,
)

SEED = 20261228
EPOCHS = 24
POSITIVES = 4
TRAINING = HOME / "training.md"
MEASURE = HOME / "evaluation.md"
REG = HOME / "jobs.json"
FITS = ("predict", "fixed", "learned")
FILES = (
    "radial/ilm/__init__.py",
    "radial/ilm/point.py",
    "radial/ilm/point_learning.py",
    "research/stream_runtime.py",
    "research/stream_legend.py",
    "research/train_stream_glance.py",
    "research/train_stream_corpus.py",
    "research/vision_paths.py",
    "research/check_ilm_paper.py",
    "research/ilm_book_training.py",
    "research/train_book_point.py",
    "research/ilm_book_addresses.py",
    "tests/test_book_point_course.py",
    "tests/test_ilm_point.py",
    "tests/test_ilm_point_learning.py",
)


def paths(mode):
    check(mode in FITS, "model")
    return HOME / "fits" / f"{mode}.json", CACHE / "fits" / mode


def inputs(ink):
    check(sha(LEDGER) == ink, "input ledger")
    x = read(LEDGER)
    check(x["binds"] == pinned(sha(PLAN), sha(PREPARE)), "measurements")
    collection = read(PREPARE)
    for label, stats in x["totals"].items():
        pages = [p for p in x["pages"] if p["part"] == label]
        check(len(pages) == stats["pages"] == collection["counts"][label]["pages"], "page count")
        check(
            sum(len(p["cases"]) for p in pages)
            == stats["questions"]
            == collection["counts"][label]["questions"],
            "question count",
        )
    check(len({p["page"] for p in x["pages"]}) == len(x["pages"]), "duplicate page")
    return x


def steps(pages, epochs=EPOCHS, seed=SEED):
    """Exactly one visit per positive and per matched negative in each epoch."""
    rng = np.random.default_rng(seed)
    for e in range(epochs):
        batches = []
        for j, row in enumerate(pages):
            if row["part"] != "fit":
                raise ValueError("Forbidden training source")
            n = len(row["cases"])
            order = rng.permutation(n).tolist()
            for i in range(0, n, POSITIVES):
                a = order[i : i + POSITIVES]
                batches.append((e, j, a + [x + n for x in a]))
        for i in rng.permutation(len(batches)):
            yield batches[int(i)]


def fit_pages(record):
    return [r for r in record["pages"] if r["part"] == "fit"]


def data_path(row):
    p = INNER / f"{row['page']}.npz"
    check(sha(p) == row["sha256"], "changed page")
    return p


@dataclass(frozen=True)
class Page:
    first: Field
    second: Field
    link: teach.Link
    requests: Request
    target: torch.Tensor

    def batch(self, which):
        q = self.requests
        # One independent page, many questions in a single forward.
        return teach.Lesson(
            self.first,
            self.second,
            self.link,
            Request(q.glyphs[:, which], q.lengths[:, which]),
            self.target[:, which],
        )


def load(row, device):
    check(row["part"] == "fit", "no held pages")
    with np.load(data_path(row), allow_pickle=False) as file:
        return page(file, row, device)


def page(data, row, device):
    check(row["part"] == "fit", "no held pages")

    def tensor(x, dtype=torch.long):
        return torch.as_tensor(x, dtype=dtype, device=device).contiguous()

    def view(view):
        u = data[view]
        bands = data[view + "_lines"]
        check(
            len(u) == row[view]
            and u.shape == (len(bands), SIZE)
            and len(u)
            and (np.diff(bands) >= 0).all(),
            "layout",
        )
        return Field(tensor(u, torch.uint8)[None], tensor(bands)[None])

    a, b = view("phase"), view("rate")
    totals = data["pairs"]
    maps = [data[k] for k in ("first", "second")]
    for i, idx in enumerate(maps):
        check(len(idx) == (len(a.lines[0]), len(b.lines[0]))[i] and (idx >= -1).all(), "mapping length")
        observed = np.bincount(idx[idx >= 0], minlength=len(totals))
        check(len(observed) == len(totals) and np.array_equal(observed, totals[:, i]), "region sizes")
        check((totals[:, i] > 0).all(), "empty region")
    link = teach.Link(*(tensor(r)[None] for r in maps), tensor(totals))
    queries = data["query"]
    n = len(row["cases"])
    length = data["length"]
    check(
        queries.shape == (2 * n, 1, MAX_KEY, SIZE)
        and length.shape == (2 * n,)
        and np.all((length > 0) & (length <= MAX_KEY)),
        "keys",
    )
    q = Request(tensor(queries[:, 0], torch.uint8)[None], tensor(length)[None])
    answer = data["answers"]
    check(
        answer.shape == (2 * n, 2) and (answer[:n] >= -1).all() and (answer[n:] == -2).all(),
        "absence labels",
    )
    index = answer[answer >= 0]
    ends = index // MAX_SPAN + index % MAX_SPAN
    lines = data["phase_lines"]
    check((ends < len(lines)).all() and (lines[index // MAX_SPAN] == lines[ends]).all(), "training crop")
    return Page(a, b, link, q, tensor(answer)[None])


def manifest(pin):
    ledger = inputs(pin)
    fit = fit_pages(ledger)
    plan = list(steps(fit))
    for p in fit:
        data_path(p)

    def size(net):
        return sum(x.numel() for x in net.parameters())

    kinds = {}
    with torch.random.fork_rng(devices=[]):
        for mode in FITS:
            torch.manual_seed(SEED)
            model = teach.Apprentice(mode)
            kinds[mode] = dict(
                reader=size(model.model),
                training=size(model),
                teacher=size(model.teacher),
                predictor=size(model.predictor),
            )
    check(max(v["reader"] for v in kinds.values()) < 150000, "reader limit")
    return dict(
        methods=list(FITS),
        counts=kinds,
        steps=len(plan),
        seed=SEED,
        epochs=EPOCHS,
        plan=commit(plan),
        asks=sum(len(t) for _, _, t in plan),
        blocks=teach.BLOCK,
        rate=teach.RATE,
        ema=teach.DECAY,
        ledger=pin,
        course=ledger["totals"]["fit"],
        binds={str(p): sha(p) for p in (LEDGER, TRAINING, MEASURE, PREPARE, PLAN, *FILES)},
    )


def confirm(pin, mode, expected):
    card, folder = paths(mode)
    check(pin and sha(REG) == pin and expected and sha(card) == expected, "terminal receipt")
    info = read(card)
    check(
        info["registration"] == pin and info["mode"] == mode and info["steps"] == read(REG)["steps"],
        "wrong run",
    )
    file = folder / "weights.safetensors"
    check(
        sha(file) == info["weights"] and sha(folder / "progress.json") == info["progress"],
        "weights or log",
    )
    return file
