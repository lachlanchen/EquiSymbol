"""Read questions as pictures and freeze each physical response before consulting any sites."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from radial import stream_parallel_reader as model
from radial.stream_unlabelled_reader import Input
from research import (
    train_stream_parallel as train,
    emit_stream_glance as base,
    emit_stream_link as link,
    screen_stream_parallel as screen,
)
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

data = train.data
DEST = data.PRIVATE / "outputs"
FREEZE = data.PUBLIC / "freeze.json"
ARMS = ("shift", *train.ARMS, "pages")
ORIGINALS = {"mixed": 1026, "extra": 1203, "altered": 476, "development": 1818}
EXTRAS = ("mixed", "extra")
STUDIES = {k: v * (2 if k in EXTRAS else 1) for k, v in ORIGINALS.items()}
ORDER = ("original", "alternate", "erased")
FILES = {"answers.zip", "answers.jsonl.gz", *(arm + ".logits" for arm in ARMS)}
CODE = [
    "research/emit_stream_parallel.py",
    "radial/stream_parallel_reader.py",
    "research/emit_stream_link.py",
    "research/screen_stream_parallel.py",
    *base.BOUND,
    *data.CODE,
    *train.CODES,
]
BATCH = 16
REQUESTS = "01ea35c91f7bfc652cd8f964b72f88426e6e4f44e2f6d63a29602f50564fdc04"
SUPPORT = 151_863_285


# The signed training manifest includes a fresh analytic gradient comparison.
@torch.inference_mode(False)
def authenticate(reg, exposure, shift, *pins):
    if (
        not __debug__
        or not reg
        or sha(train.REG) != reg
        or not exposure
        or sha(screen.REPORT) != exposure
        or len(pins) != 3
    ):
        raise ValueError("Missing registrations or fit files")
    record = read(train.REG)
    dataset = train.plan.MATERIAL
    assert data.closed(dataset)["development"]["questions"] * 3 == ORIGINALS["development"]
    assert record == train.manifest(record["compiled"])
    assert read(screen.REPORT)["enrollment"] == dataset
    assert record["earlier"] == base.REG
    basis = train.earlier.document("find", "shift", shift, base.REG, sha(train.earlier.ADMISSION))
    assert sha(link.data.SCHEDULE) == link.training.SOURCE
    assert tuple(model.ARMS) == train.ARMS
    for arm, pin in zip(train.ARMS, pins, strict=True):
        path, folder = train.paths(arm)
        assert pin and sha(path) == pin
        fit = read(path)
        assert fit["arm"] == arm and fit["ancestor"] == shift and fit["registration"] == reg
        assert fit["steps"] == fit["total"] == record["total"]["steps"]
        assert fit["initial"] == basis["final"] != fit["final"]
        assert fit["progress"] == sha(folder / "history.json")
        assert fit["weights"] == sha(folder / "weights.safetensors") and fit["file"] == str(
            folder / "weights.safetensors"
        )
    return dict(
        registration=reg,
        exposure=exposure,
        source=dataset,
        previous=base.source_checks(),
        inputs=link.training.SOURCE,
        shift=shift,
        terminals=dict(zip(train.ARMS, pins, strict=True)),
        code={k: sha(k) for k in CODE},
    )


def source(which):
    if which == "mixed":
        _, joint = base.lexicon()
        for s, q, p in base.roster("primary", joint):
            if s["view"] == "mixed":
                yield s["index"], s["view"], q, p
    elif which == "extra":
        for s, q, p in base.extra.read_source(base.FRESH, future=True):
            yield s["index"], "same", q, p
    elif which == "altered":
        for s, q, p, _ in link.data.inputs(link.training.SOURCE):
            if s["view"] != "same":
                yield s["index"], s["view"], q, p
    elif which == "development":
        info = data.closed(train.plan.MATERIAL)
        bank = data.restore(info, "development")
        for row in data.rows(info, "development"):
            for mode in ORDER:
                yield row["uid"], mode, *data.view(row, bank, mode)
    else:
        raise ValueError("Unknown study")


def digest(items):
    h = sha256()
    for x in items:
        if x["section"] in EXTRAS and x["view"] == "erased":
            continue
        h.update((x["q_pixels"] + x["p_pixels"]).encode())
    return h.hexdigest()


def requests():
    for r, q, p in original():
        yield r, q, p
        if r["section"] in EXTRAS:
            yield r | dict(view="erased"), q, p


def support(rows):
    def width(row):
        n = row["sizes"][1]
        w = min(n, 96)
        return w * n - w * (w - 1) // 2

    extra = sum(width(r) for r in rows if r["view"] == "erased" and r["section"] in EXTRAS)
    assert sum(map(width, rows)) == SUPPORT + extra
    return len(ARMS) * (SUPPORT + extra)


def erase(state, rows):
    raw = state.page
    selected = torch.tensor([x["view"] == "erased" for x in rows], device=state.bank.device)
    hidden = base.whole.blank_question(raw)
    ids = torch.where(selected[:, None], hidden.source, raw.source)
    layout = torch.where(selected[:, None, None], hidden.layout, raw.layout)
    return Input(raw._replace(source=ids, layout=layout), state.bank)


def original():
    for which, count in ORIGINALS.items():
        seen = set()
        for uid, mode, q, p in source(which):
            assert 0 < len(q) and 0 < len(p) and len(q) + len(p) <= 960
            assert (uid, mode) not in seen
            seen.add((uid, mode))
            assert q == q.strip_labels() and p == p.strip_labels()
            yield (
                dict(
                    section=which,
                    uid=uid,
                    view=mode,
                    sizes=[len(q), len(p)],
                    q_pixels=q.fingerprint,
                    p_pixels=p.fingerprint,
                ),
                q,
                p,
            )
        assert len(seen) == count, (which, len(seen), count)


def emit(inputs, folder, nets):
    used = set()
    items = []
    count = Counter()
    elapsed = Counter()
    start = perf_counter()

    def clock():
        torch.cuda.synchronize()
        return perf_counter()

    with ExitStack() as group:
        z = group.enter_context(ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED))
        ledgers = {k: group.enter_context((folder / (k + ".logits")).open("xb")) for k in ARMS}
        while pack := list(islice(inputs, BATCH)):
            rows = [s | dict(scores={}, arms={}) for s, _, _ in pack]
            pairs = [(q, p) for _, q, p in pack]
            items.extend(rows)
            begin = clock()
            low = nets["shift"].observe(pairs)
            elapsed["small_camera"] += clock() - begin
            begin = clock()
            big = nets["pages"].observe(pairs)
            elapsed["large_camera"] += clock() - begin
            base.equal_source(low, big)
            low, big = erase(low, rows), erase(big, rows)
            base.equal_source(low, big)
            for arm in ARMS:
                state = big if arm == "pages" else low

                def save(called, scores, state=state, arm=arm, rows=rows):
                    assert called is state
                    count["legal"] += base.previous.store_logits(arm, ledgers[arm], rows, scores)

                begin = clock()
                choices = nets[arm].choose(pairs, state, record=save)
                elapsed[arm] += clock() - begin
                for row, (_, p), out in zip(rows, pairs, choices, strict=True):
                    row["arms"][arm] = base.emit_row(out, arm, p, z, used)
                    count[arm] += 1
            if len(items) % 256 == 0:
                print(len(items), items[-1]["section"], round(clock() - start, 2), flush=True)
    assert Counter(r["section"] for r in items) == STUDIES and all(count[k] == len(items) for k in ARMS)
    assert all(list(v["scores"]) == list(v["arms"]) == list(ARMS) for v in items)
    assert count["legal"] == support(items)
    assert digest(items) == REQUESTS
    save_rows(folder / "answers.jsonl.gz", items)
    assert set(f.name for f in folder.iterdir()) == FILES
    return dict(
        rows=len(items),
        counts=count,
        sections=STUDIES,
        unique=len(used),
        seconds=clock() - start,
        times=elapsed,
        files={k: sha(folder / k) for k in sorted(FILES)},
    )


def collect(reg, exposure, shift, *pins):
    start = perf_counter()
    if DEST.exists() or FREEZE.exists():
        raise ValueError("Preserve recorded answers")
    torch.set_num_threads(1)
    base.previous.fit.data.lens.numerical()
    with train.job(0.64) as owner, TemporaryDirectory(dir=data.PRIVATE) as tmp:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = train.energy(owner.gpus)
        bind = authenticate(reg, exposure, shift, *pins)
        nets = {
            "shift": base.Reader.load("shift", shift, device=owner.device),
            **{k: model.load(k, pin, device=owner.device) for k, pin in bind["terminals"].items()},
            "pages": base.whole.load(base.PAGES, device=owner.device),
        }
        assert nets["pages"].joint is None
        folder = Path(tmp)
        report = emit(iter(requests()), folder, nets)
        assert authenticate(reg, exposure, shift, *pins) == bind
        report.update(
            bindings=bind, energy_mJ=[entry, train.energy(owner.gpus)], cost=train.guard(start)
        )
        folder.rename(DEST)
        write(FREEZE, report)
        print("frozen", sha(FREEZE), report["counts"], report["cost"])


def recorded(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Require signed predictions")
    report = read(FREEZE)
    h = report["bindings"]
    assert h == authenticate(h["registration"], h["exposure"], h["shift"], *h["terminals"].values())
    assert report["files"] == {k: sha(DEST / k) for k in sorted(FILES)}
    rows = list(load_rows(DEST / "answers.jsonl.gz", report["files"]["answers.jsonl.gz"]))
    assert len(rows) == sum(STUDIES.values()) == report["rows"]
    assert Counter(r["section"] for r in rows) == STUDIES
    assert all(list(v["scores"]) == list(v["arms"]) == list(ARMS) for v in rows)
    assert report["counts"]["legal"] == support(rows) and digest(rows) == REQUESTS
    return report, rows


if __name__ == "__main__":
    with torch.inference_mode():
        collect(*sys.argv[1:])
