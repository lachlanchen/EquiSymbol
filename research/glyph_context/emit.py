"""Freeze the same glyph requests for every same-glyph training condition."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from research import emit_stream_parallel as prior
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from . import train
from research.answer_prediction.emit import PREVIOUS

PUBLIC = train.PUBLIC
DEST = train.PRIVATE / "answers"
FREEZE = PUBLIC / "freeze.json"
NAMES = train.ARMS
FILES = ("answers.zip", "rows.gz", *(x + ".logits" for x in NAMES))
CODE = sorted(
    set(
        [
            *prior.CODE,
            *train.FILES,
            "research/glyph_context/emit.py",
            "research/answer_prediction/emit.py",
            "research/stream_exam_kit.py",
        ]
    )
)


def bindings(trial, proofs):
    if not __debug__ or sha(train.TRIAL) != trial or sha(prior.FREEZE) != PREVIOUS:
        raise ValueError("Wrong trial or reference roster")
    contract = read(train.TRIAL)["bindings"]
    # This identity check includes a small autograd fixture, even for inference.
    with torch.inference_mode(False), torch.enable_grad():
        assert train.signature(contract["teacher"]) == contract
    draw = train.paths(train.task.DRAW)[0]
    pretrain = sha(draw)
    terminals = dict(zip(NAMES, proofs, strict=True))
    for arm, pin in terminals.items():
        dest, folder = train.paths(arm)
        assert sha(dest) == pin
        fit = read(dest)
        assert fit["job"]["arm"] == arm and fit["job"]["trial"] == trial
        assert fit["job"]["parent"] == pretrain
        assert fit["readout"] == read(draw)["readout"]
        assert fit["job"]["initial_model"] == read(draw)["final"]
        assert fit["weights"] == sha(folder / "weights.safetensors")
    assert len({read(train.paths(k)[0])["job"]["initial"] for k in terminals}) == 1
    return dict(
        trial=trial,
        pretrain=pretrain,
        terminals=terminals,
        roster=PREVIOUS,
        protocol=train.index.PROTOCOL,
        code={k: sha(k) for k in CODE},
    )


@torch.inference_mode()
def predictions(folder, nets):
    rows = []
    count = Counter()
    distinct = set()
    original = iter(prior.requests())
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED))
        streams = {k: stack.enter_context((folder / (k + ".logits")).open("xb")) for k in NAMES}
        while bundle := list(islice(original, prior.BATCH)):
            items = [dict(**s, arms={}, scores={}) for s, _, _ in bundle]
            pairs = [(q, p) for _, q, p in bundle]
            obs = prior.erase(nets[NAMES[0]].observe(pairs), items)
            for name in NAMES:
                reader = nets[name]

                def capture(view, s, k=name, current=obs, batch=items):
                    assert view is current
                    count["legal"] += prior.base.previous.store_logits(k, streams[k], batch, s)

                outs = reader.choose(pairs, obs, record=capture)
                for row, (_, src), out in zip(items, pairs, outs, strict=True):
                    row["arms"][name] = prior.base.emit_row(out, name, src, archive, distinct)
                    count["returns"] += 1
            rows.extend(items)
            if len(rows) % 512 == 0:
                print("answers", len(rows), count["returns"], flush=True)
    assert len(rows) == 6752 and prior.digest(rows) == prior.REQUESTS
    assert Counter(r["section"] for r in rows) == prior.STUDIES
    assert count["legal"] * len(prior.ARMS) == prior.support(rows) * len(NAMES)
    assert count["returns"] == len(NAMES) * len(rows)
    save_rows(folder / "rows.gz", rows)
    return dict(
        counts=dict(count),
        requests=len(rows),
        distinct=len(distinct),
        files={f: sha(folder / f) for f in FILES},
    )


def frozen(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Need independently pinned responses")
    doc = read(FREEZE)
    b = doc["bindings"]
    assert tuple(b["terminals"]) == NAMES and b == bindings(b["trial"], b["terminals"].values())
    assert doc["files"] == {f: sha(DEST / f) for f in FILES}
    return doc, load_rows(DEST / "rows.gz", doc["files"]["rows.gz"])


def collect(trial, *proofs):
    t = perf_counter()
    if DEST.exists() or FREEZE.exists():
        raise FileExistsError(DEST)
    train.bounds(20, True)
    prior.base.previous.fit.data.lens.numerical()
    b = bindings(trial, proofs)
    with train.job(0.64) as run, TemporaryDirectory(dir=train.PRIVATE) as tmp:
        assert run.world == 1
        before = train.energy(run.gpus)
        nets = {k: train.restore(k, v, trial, run.device) for k, v in b["terminals"].items()}
        folder = Path(tmp)
        doc = predictions(folder, nets)
        assert b == bindings(trial, proofs)
        doc.update(bindings=b, cost=train.original.guard(t), board=[before, train.energy(run.gpus)])
        folder.rename(DEST)
        write(FREEZE, doc)
        print(sha(FREEZE), doc["counts"], doc["cost"], flush=True)


if __name__ == "__main__":
    collect(*sys.argv[1:])
