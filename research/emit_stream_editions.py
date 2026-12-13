"""Return picture spans on two question and page editions without catalogue labels."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import gc
import sys

import torch

from research import prepare_stream_editions as source
from research import emit_stream_image_pointer as run
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write, read


ARMS = tuple(run.replay.fit.NAMES)
MEASURED = {a + ".logits" for a in ARMS} | {"native.u8", "partner.u8"}
ROOT = source.LOCAL / "outputs"
FROZEN = source.OUT / "freeze.json"
SCRIPT = "research/emit_stream_editions.py"


def addresses(pin):
    rows = []
    for k in source.inputs(pin):
        for edition in source.EDITIONS:
            rows.append(
                dict(index=len(rows), initial=k["index"], edition=edition, **k["editions"][edition])
            )
    assert len(rows) == 688
    return rows


def fetch(archive, joint, row):
    obs = []
    for k in ("question", "source"):
        packet = archive.read(row[k])
        assert run.cases.h(packet) == row[k]
        obs.append(run.cases.checked(joint, packet))
    return tuple(obs)


def validate(original):
    if not original or sha(run.CLOSURE) != original:
        raise ValueError("Require unaltered mixed emissions")
    v = read(run.CLOSURE)
    b, _ = run.releases(v["bindings"]["proof"])
    assert b == v["bindings"]
    return b


def closed(pin):
    if not pin or sha(FROZEN) != pin:
        raise ValueError("Require a signed release for both editions and all readers")
    info = read(FROZEN)
    assert info["script"] == sha(SCRIPT)
    assert info["models"] == validate(info["original"])["models"]
    requests = addresses(info["sources"])
    assets = info["files"]
    assert set(assets) == MEASURED | {"answers.zip", "answers.jsonl.gz"}
    assert all(sha(ROOT / k) == v for k, v in assets.items())
    rows = list(load_rows(ROOT / "answers.jsonl.gz", assets["answers.jsonl.gz"]))
    for q, x in zip(requests, rows, strict=True):
        assert all(x[k] == v for k, v in q.items())
        assert set(x["arms"]) == set(x["observations"]) == set(x["scores"]) == set(ARMS)
    return info, rows


@torch.inference_mode()
def collect(arm, pin, dev, bank, rows, files, seen, archive):
    t = perf_counter()
    reader = run.Reader.load(arm, pin, device=dev)
    torch.cuda.synchronize()
    ready = perf_counter()
    count = Counter()
    for i in range(0, len(rows), run.BATCH):
        group = rows[i : i + run.BATCH]
        fields = [fetch(bank, reader.joint, r) for r in group]
        for r, (q, s) in zip(group, fields, strict=True):
            assert len(q) + len(s) == r.setdefault("cells", len(q) + len(s))

        def note(state, z, omit):
            assert not omit
            run.observed(arm, state, z, omit, group, rows, files)

        results = reader.predict(fields, observe=note, verify=True)[arm]
        for x, y in zip(group, results, strict=True):
            run.persist(arm, y, x, archive, seen, count)
        if i % (run.BATCH * 20) == 0:
            print(arm, i + len(group), dict(count), round(perf_counter() - t, 2), flush=True)
    torch.cuda.synchronize()
    return dict(load=ready - t, seconds=perf_counter() - ready, counts=dict(count))


def main(pin, original):
    t = perf_counter()
    if not __debug__ or FROZEN.exists() or ROOT.exists():
        raise ValueError("Keep the complete first panel")
    torch.set_num_threads(1)
    run.lens.numerical()
    sealed = validate(original)
    rows = [dict(**k, arms={}, observations={}, scores={}) for k in addresses(pin)]
    models = sealed["models"]
    with run.lens.job(0.8) as worker, TemporaryDirectory(dir=source.LOCAL) as folder:
        power = run.lens.energy(worker.gpus)
        root = Path(folder)
        stats = {}
        seen = set()
        with ExitStack() as stack:
            bank = stack.enter_context(ZipFile(source.LOCAL / "pages.zip"))
            archive = stack.enter_context(ZipFile(root / "answers.zip", "x"))
            handles = {k: stack.enter_context((root / k).open("xb")) for k in sorted(MEASURED)}
            for arm in ARMS:
                stats[arm] = collect(arm, models[arm], worker.device, bank, rows, handles, seen, archive)
                gc.collect()
                torch.cuda.empty_cache()
        end = run.lens.energy(worker.gpus)
        assert all(tuple(r["arms"]) == ARMS for r in rows)
        save_rows(root / "answers.jsonl.gz", rows)
        assert sealed == validate(original)
        report = dict(
            sources=pin,
            original=original,
            script=sha(SCRIPT),
            questions=len(rows),
            distinct=len(seen),
            files={p.name: sha(p) for p in root.iterdir()},
            models=models,
            results=stats,
            energy_before=power,
            energy_after=end,
            cost=run.lens.limits(t, worker),
        )
        root.rename(ROOT)
    write(FROZEN, report)
    print(sha(FROZEN), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
