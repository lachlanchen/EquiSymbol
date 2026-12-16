"""Freeze complete two-stream answers, including the role of the predictive readout."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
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

PUBLIC = train.PUBLIC
DEST = train.PRIVATE / "answers"
FREEZE = PUBLIC / "freeze.json"
PREVIOUS = "f1f4381e48105d412c245148f3f753ad706c811a417b47e003671ea79469678c"
ADDITION = "926147780cd379dc11fc66a155f38e8e022446a127fe316da81d58416792f139"
OFF = "-without"
NAMES = (*train.MODES, *(k + OFF for k in train.MODES))
FILES = ("answers.zip", "rows.gz", *(x + ".logits" for x in NAMES))
CODE = sorted(
    set([*prior.CODE, *train.FILES, "research/answer_prediction/emit.py", "research/stream_exam_kit.py"])
)


@contextmanager
def omit(network):
    """Suppress only the agreement readout. Never alter a parameter or the encoder states."""

    def no_keys(module, args, out):
        return out[0], torch.zeros_like(out[1])

    handle = network.local.register_forward_hook(no_keys)
    try:
        yield
    finally:
        handle.remove()


def bindings(trial, proofs):
    if not __debug__ or sha(train.TRIAL) != trial or sha(prior.FREEZE) != PREVIOUS:
        raise ValueError("Wrong trial or reference roster")
    assert sha(PUBLIC / "contribution.md") == ADDITION
    terminals = dict(zip(train.MODES, proofs, strict=True))
    for arm, pin in terminals.items():
        dest, folder = train.paths(arm)
        assert sha(dest) == pin
        fit = read(dest)
        assert fit["job"]["mode"] == arm and fit["job"]["trial"] == trial
        assert fit["weights"] == sha(folder / "weights.safetensors")
    return dict(
        trial=trial,
        terminals=terminals,
        roster=PREVIOUS,
        diagnostic=ADDITION,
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
                reader = nets[name.removesuffix(OFF)]

                def capture(view, s, k=name, current=obs, batch=items):
                    assert view is current
                    count["legal"] += prior.base.previous.store_logits(k, streams[k], batch, s)

                with omit(reader.layer) if name.endswith(OFF) else nullcontext():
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
    assert tuple(b["terminals"]) == train.MODES and b == bindings(b["trial"], b["terminals"].values())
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
        doc.update(bindings=b, cost=train.guard(t), board=[before, train.energy(run.gpus)])
        folder.rename(DEST)
        write(FREEZE, doc)
        print(sha(FREEZE), doc["counts"], doc["cost"], flush=True)


if __name__ == "__main__":
    collect(*sys.argv[1:])
