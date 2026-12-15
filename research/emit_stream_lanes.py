"""Freeze internal grouping, scores on legal locations and untouched returned RGBA."""

from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch
import numpy as np
from safetensors.torch import load_file

from radial.stream_unlabelled_reader import ink_output
from radial.stream_glance_reader import Reader
from radial.stream_glance import Selector, INTERVAL
from radial import stream_lanes as lanes
from research import emit_stream_parallel as prior, train_stream_lanes as training
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows

REG = "1b2f8d6cf61763ed9c640d31200004bf07992d06ee5cb3e1b53ca2c8e87d45d7"
ARMS = ("more", "lanes")
HOME = training.PUB
DEST = training.LOC / "generation"
FREEZE = HOME / "freeze.json"
FILES = ("scores.f32", "answers.jsonl.gz", "pixels.zip")
CODE = (
    "research/emit_stream_lanes.py",
    "research/emit_stream_parallel.py",
    "research/emit_stream_glance.py",
    "radial/stream_glance_reader.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_passage_pointer.py",
    "radial/stream_thumbnail.py",
    "radial/stream_folio.py",
)


@lru_cache(maxsize=960)
def legal(n):
    starts = np.arange(n)
    return np.flatnonzero((starts[:, None] + np.arange(INTERVAL)[None, :] < n).reshape(-1))


def metadata(arm, pin):
    assert arm in ARMS
    path = training.FIT if arm == "lanes" else training.study.paths(arm)[0]
    assert sha(path) == pin
    r = read(path)
    assert r["arm"] == arm and r["ancestor"] == training.PARENT and r["parameters"] == 381666
    assert r["steps"] == 14830 == r["total"] and sha(r["file"]) == r["weights"]
    return r


def bind(fit, reference):
    if not __debug__ or sha(training.REG) != REG or sha(prior.FREEZE) != reference:
        raise ValueError("Missing paired control")
    assert training.design() == read(training.REG)
    original = read(prior.FREEZE)
    assert original["bindings"]["terminals"]["more"] == training.MORE
    assert original["bindings"]["registration"] == training.ORDER
    assert original["bindings"]["shift"] == training.PARENT
    mm = metadata("more", training.MORE)
    ll = metadata("lanes", fit)
    assert (
        ll["initial"] == mm["initial"] and ll["registration"] == REG and ll["baseline"] == training.MORE
    )
    assert ll["bytes"] == mm["bytes"] and ll["final"] != mm["final"]
    return dict(
        registration=REG,
        baseline=training.MORE,
        fit=fit,
        previous=reference,
        code={k: sha(k) for k in CODE},
        requests=prior.REQUESTS,
    )


def deploy(arm, pin, device="cpu"):
    m = metadata(arm, pin)
    layer = Selector("shift")
    layer.load_state_dict(load_file(m["file"]), strict=True)
    assert training.study.earlier.signature(layer) == m["final"]
    return Reader(layer.to(device).eval().requires_grad_(False), fit=pin)


def returned(scores, idx, site):
    others = np.array(scores)
    others[site] = -np.inf
    second = others.max()
    return int(idx[site]), float(np.exp(scores[site])), float(np.exp(second))


def rates(grid, idx):
    details, logmix = lanes.combine(grid)
    assert np.isfinite(logmix).all()
    normalized = grid.astype("f8")
    normalized -= np.logaddexp.reduce(normalized, axis=1, keepdims=True)
    calls = [returned(pr, idx, k) for pr, k in zip(normalized, details["choices"], strict=True)]
    calls.append(returned(logmix, idx, details["pooled"]))
    return details, calls


def compact_grid(x, q, n):
    idx = legal(n)
    grid = x[:, q * INTERVAL : (q + n) * INTERVAL][:, idx]
    assert np.isfinite(grid).all() and np.count_nonzero(~np.isneginf(x)) == grid.size
    return np.ascontiguousarray(grid, dtype="<f4")


def evaluate(readers, artists, items, z, fp, seen):
    original = [q | dict(answers={}) for q, _, _ in items]
    pairs = [(q, p) for _, q, p in items]
    state = prior.erase(readers["more"].observe(pairs), original)
    for arm in ARMS:
        field = artists[arm]
        grids = []
        for phase in range(4):
            field.field.origin = phase
            x = field(state.page, state.bank)
            if phase == 0:
                stock = readers[arm].layer(state.page, state.bank)
                assert torch.equal(x, stock)
            grids.append(x)
        full = torch.stack(grids, dim=1).float().cpu().numpy()
        for row, (_, source), x in zip(original, pairs, full, strict=True):
            q, n = row["sizes"]
            grid = compact_grid(x, q, n)
            cursor = fp.tell()
            blob = grid.tobytes()
            fp.write(blob)
            details, answers = rates(grid, legal(n))
            result = [
                prior.base.emit_row(ink_output(source, route), arm, source, z, seen) for route in answers
            ]
            row["answers"][arm] = dict(
                begin=cursor,
                span_count=grid.shape[1],
                signature=sha256(blob).hexdigest(),
                details=details,
                returns=result,
            )
    return original


@torch.no_grad()
def collect(fit, reference):
    if DEST.exists() or FREEZE.exists() or not __debug__:
        raise ValueError("Keep the first result")
    begin = perf_counter()
    prior.base.previous.fit.data.lens.numerical()
    with training.job(0.64) as owner, TemporaryDirectory(dir=training.LOC) as temp:
        assert owner.world == 1 and torch.get_num_threads() == 1
        energy = training.energy(owner.gpus)
        b = bind(fit, reference)
        nets = {
            a: deploy(a, pin, owner.device) for a, pin in zip(ARMS, (training.MORE, fit), strict=True)
        }
        artists = {a: lanes.reader().eval().requires_grad_(False).to(owner.device) for a in ARMS}
        for a in ARMS:
            artists[a].load_state_dict(nets[a].layer.state_dict(), strict=True)
        inputs = iter(prior.requests())
        folder = Path(temp)
        seen = set()
        rows = []
        with ExitStack() as stack:
            fp = stack.enter_context((folder / FILES[0]).open("xb"))
            z = stack.enter_context(ZipFile(folder / FILES[2], "x", compression=ZIP_DEFLATED))
            while pack := list(islice(inputs, prior.BATCH)):
                rows.extend(evaluate(nets, artists, pack, z, fp, seen))
                if len(rows) % 256 == 0:
                    print(len(rows), len(seen), round(perf_counter() - begin, 2), flush=True)
                    training.study.guard(begin)
        assert prior.digest(rows) == prior.REQUESTS and len(rows) == sum(prior.STUDIES.values())
        count = prior.support(rows) // len(prior.ARMS)
        assert (folder / FILES[0]).stat().st_size == count * 4 * len(ARMS) * 4
        save_rows(folder / FILES[1], rows)
        files = {f: sha(folder / f) for f in FILES}
        assert bind(fit, reference) == b
        cost = training.study.guard(begin)
        record = dict(
            bindings=b,
            files=files,
            grids=len(rows) * len(ARMS) * 4,
            requests=len(rows),
            choices=len(rows) * len(ARMS) * 5,
            legal=count,
            stored=len(seen),
            matched_zero=2 * len(rows),
            cost=cost,
            energy=[energy, training.energy(owner.gpus)],
        )
        folder.rename(DEST)
        write(FREEZE, record)
        print(sha(FREEZE), cost, flush=True)


def frozen(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Need both output streams")
    info = read(FREEZE)
    b = info["bindings"]
    assert bind(b["fit"], b["previous"]) == b
    assert {f: sha(DEST / f) for f in FILES} == info["files"]
    rows = list(load_rows(DEST / FILES[1], info["files"][FILES[1]]))
    assert prior.digest(rows) == prior.REQUESTS and len(rows) == info["requests"] == sum(
        prior.STUDIES.values()
    )
    return info, rows


if __name__ == "__main__":
    collect(*sys.argv[1:])
