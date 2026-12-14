"""Joint blinded predictions for the unassigned-sign rotation."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import torch

from research import emit_stream_swaps as fit, reserve_stream_rotation as data
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows

run = data.run
SOURCE = "685dc598b1155e9c8fa6f2ea80153ec4508c26f0c5eb44566cc4e79d91e255c5"
FREEZE = data.PUBLIC / "freeze.json"
PRIVATE = data.PRIVATE / "outputs"
ARMS = ("shift", *fit.fit.ARMS)
FILES = {"answers.zip", "answers.jsonl.gz", *(k + ".logits" for k in ARMS)}
CODE = ("research/emit_stream_rotation.py",)


def bindings(reserve, trial):
    if not __debug__ or reserve != SOURCE or not trial or sha(fit.FREEZE) != trial:
        raise ValueError("Original source and complete visual continuations required")
    data.verify(reserve)
    info = read(fit.FREEZE)
    pins = info["bindings"]["weights"]
    assert fit.bindings(pins) == info["bindings"]
    return dict(
        input=reserve,
        ancestors=trial,
        models=dict(zip(ARMS, (fit.PARENT, *pins), strict=True)),
        scripts={k: sha(k) for k in CODE},
    )


def restore(bound, device):
    return {
        k: (
            run.Reader.load(k, pin, device=device)
            if k == "shift"
            else fit.api.load(k, pin, device=device)
        )
        for k, pin in bound["models"].items()
    }


def capture(models, folder, sources):
    counts = Counter()
    seen = set()
    rows = []
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED))
        files = {a: stack.enter_context((folder / (a + ".logits")).open("xb")) for a in ARMS}
        for chunk in run.groups(sources):
            qs = [(q, p) for r, q, p in chunk]
            pending = [r | dict(arms={}, scores={}) for r, q, p in chunk]
            state = models["shift"].observe(qs)
            for k, reader in models.items():

                def log(obs, scores, k=k, state=state, pending=pending):
                    assert obs is state
                    counts["legal"] += run.previous.store_logits(k, files[k], pending, scores)

                replies = reader.choose(qs, state, record=log)
                for row, out, (_, source) in zip(pending, replies, qs, strict=True):
                    row["arms"][k] = run.emit_row(out, k, source, z, seen)
                    counts[k] += 1
            rows.extend(pending)
            if not len(rows) % 768:
                print("answered", len(rows), flush=True)
    for i, r in enumerate(rows):
        assert r["index"] == i and set(r["arms"]) == set(r["scores"]) == set(ARMS)
    save_rows(folder / "answers.jsonl.gz", rows)
    assert {k.name for k in folder.iterdir()} == FILES
    return dict(
        requests=len(rows),
        unique=len(seen),
        counts=counts,
        files={k: sha(folder / k) for k in sorted(FILES)},
        bytes=sum(k.stat().st_size for k in folder.iterdir()),
    )


def main(reserve, trial):
    if FREEZE.exists() or PRIVATE.exists():
        raise ValueError("Keep the original joint answers")
    start = perf_counter()
    torch.set_num_threads(1)
    run.previous.fit.data.lens.numerical()
    with fit.fit.job(0.64) as owner, TemporaryDirectory(dir=data.PRIVATE) as tmp:
        assert owner.gpus == (0,)
        before = fit.fit.energy(owner.gpus)
        bound = bindings(reserve, trial)
        models = restore(bound, owner.device)
        work = Path(tmp)
        stats = capture(models, work, data.inputs(reserve))
        assert stats["requests"] == read(data.SOURCE)["requests"] == 6144
        torch.cuda.synchronize()
        stats.update(
            begin=before,
            end=fit.fit.energy(owner.gpus),
            bindings=bound,
            cost=fit.fit.earlier.guard(start),
        )
        assert bound == bindings(reserve, trial)
        assert stats["cost"]["wall_seconds"] < 5400 and stats["cost"]["cgroup_peak"] <= 16 * 2**30
        work.rename(PRIVATE)
        write(FREEZE, stats)
        print(sha(FREEZE), stats["counts"], stats["cost"], flush=True)


def sealed(pin):
    if not pin or not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Independent output digest required")
    info = read(FREEZE)
    bound = info["bindings"]
    assert bindings(bound["input"], bound["ancestors"]) == bound
    assert set(info["files"]) == FILES == {k.name for k in PRIVATE.iterdir()}
    assert all(sha(PRIVATE / k) == h for k, h in info["files"].items())
    return info, load_rows(PRIVATE / "answers.jsonl.gz", info["files"]["answers.jsonl.gz"])


if __name__ == "__main__":
    main(*sys.argv[1:])
