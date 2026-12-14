"""All arms on the complete original enrolment, sealed before any regrading."""

from __future__ import annotations
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import torch
from radial import stream_swaps_reader as api
from research import emit_stream_glance as run, train_stream_swaps as fit
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

REG = "17d85acf2f0b721829ea3b703a1077aeb536ad689547affe403821225592c337"
PARENT = "8c4d3ca54d4798491efd495e1fdfc5bf231e46aa7180fb623eb270ddf1695e1a"
TAPE = "dcbea60ba51b12860a1b518ba54a50c8f1ddddfb4dbb6256c9de82a0f1319cac"
PRIVATE = fit.PRIVATE / "outputs"
FREEZE = fit.PUBLIC / "freeze.json"
SECTIONS = run.SECTIONS
NAMES = (*fit.ARMS, *(a + "-erased" for a in fit.ARMS))
FILES = {"answers.zip", "answers.jsonl.gz", *(k + ".logits" for k in NAMES)}
CODE = ("research/emit_stream_swaps.py", "radial/stream_swaps_reader.py", *run.BOUND)


def bindings(pins):
    if not __debug__ or len(pins) != len(fit.ARMS) or sha(fit.REG) != REG or sha(run.FREEZE) != TAPE:
        raise ValueError("Need all registered fits and the unmodified parent")
    doc = read(fit.REG)
    assert doc == fit.manifest(doc["compiled"], PARENT)
    old = read(run.FREEZE)
    assert old["bindings"] == run.fits(old["bindings"]["terminals"])
    assert old["bindings"]["terminals"]["fits"]["shift"] == PARENT
    init = set()
    for arm, pin in zip(fit.ARMS, pins, strict=True):
        label, root = fit.paths(arm)
        assert sha(label) == pin
        record = read(label)
        assert record["arm"] == arm and record["registration"] == REG and record["ancestor"] == PARENT
        assert record["steps"] == record["total"] == doc["total"]["steps"]
        assert record["weights"] == sha(record["file"]) and record["parameters"] == doc["parameters"]
        assert sha(root / "history.json") == record["progress"]
        init.add(record["initial"])
    assert len(init) == 1
    return dict(
        weights=list(pins),
        parent=PARENT,
        comparison=TAPE,
        registration=REG,
        scripts={p: sha(p) for p in CODE},
    )


def scheduled(row):
    actions = run.scheduled(row)
    if not actions:
        return ()
    return NAMES if "shift-erased" in actions else fit.ARMS


def capture(readers, joint, location):
    saved = set()
    results = []
    counts = Counter()
    timings = Counter()

    def observe(model, pairs, label):
        t = perf_counter()
        features = model.observe(pairs)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        timings[label] += perf_counter() - t
        return features

    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(location / "answers.zip", "x", compression=ZIP_DEFLATED))
        files = {a: stack.enter_context((location / (a + ".logits")).open("xb")) for a in NAMES}
        for section in SECTIONS:
            for step, block in enumerate(run.groups(run.roster(section, joint))):
                if not step % 12:
                    print(section, step, len(results), counts["actions"], flush=True)
                counts[section] += len(block)
                all_rows = [k | dict(arms={}, scores={}) for k, _, _ in block]
                results.extend(all_rows)
                pack = [(r, q, p) for r, (_, q, p) in zip(all_rows, block, strict=True) if scheduled(r)]
                if not pack:
                    continue
                pairs = [(q, p) for _, q, p in pack]
                rows = [r for r, _, _ in pack]
                measurements = observe(readers["repeat"], pairs, "small_camera")
                runs = [(readers, measurements)]
                for models, state in runs:
                    for suffix, indices in run.channels(section, rows):
                        where = [rows[j] for j in indices]
                        qs = [pairs[j] for j in indices]
                        observed = run.previous.erased(state, indices) if suffix else state
                        for arm, model in models.items():
                            key = arm + suffix

                            def store(v, scores, observed=observed, where=where, key=key):
                                assert v is observed
                                counts["legal"] += run.previous.store_logits(
                                    key, files[key], where, scores
                                )

                            now = perf_counter()
                            replies = model.choose(qs, observed, record=store)
                            if observed.bank.is_cuda:
                                torch.cuda.synchronize()
                            timings[key] += perf_counter() - now
                            for (_, source), r, reply in zip(qs, where, replies, strict=True):
                                counts[key] += 1
                                counts["actions"] += 1
                                r["arms"][key] = run.emit_row(reply, key, source, archive, saved)
    for r in results:
        assert set(r["arms"]) == set(r["scores"]) == set(scheduled(r))
    assert sum(len(scheduled(r)) for r in results) == counts["actions"]
    save_rows(location / "answers.jsonl.gz", results)
    assert {p.name for p in location.iterdir()} == FILES
    return dict(
        counts=counts,
        times=timings,
        unique=len(saved),
        replies=len(results),
        files={p.name: sha(p) for p in sorted(location.iterdir())},
        bytes=sum(p.stat().st_size for p in location.iterdir()),
    )


def closed(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Supply the external joint release digest")
    info = read(FREEZE)
    assert info["bindings"] == bindings(info["bindings"]["weights"])
    assert set(info["files"]) == FILES == {k.name for k in PRIVATE.iterdir()}
    assert all(sha(PRIVATE / k) == h for k, h in info["files"].items())
    return info, load_rows(PRIVATE / "answers.jsonl.gz", info["files"]["answers.jsonl.gz"])


def main(*pins):
    if FREEZE.exists() or PRIVATE.exists():
        raise ValueError("Preserve all emitted answers")
    t = perf_counter()
    torch.set_num_threads(1)
    run.previous.fit.data.lens.numerical()
    with fit.job(0.64) as owner, TemporaryDirectory(dir=fit.PRIVATE) as tmp:
        assert owner.gpus == (0,)
        start = fit.energy(owner.gpus)
        binding = bindings(pins)
        _, joint = run.lexicon()
        t0 = perf_counter()
        readers = {a: api.load(a, p, device=owner.device) for a, p in zip(fit.ARMS, pins, strict=True)}
        torch.cuda.synchronize()
        load_time = perf_counter() - t0
        root = Path(tmp)
        result = capture(readers, joint, root)
        old = read(run.FREEZE)
        assert result["replies"] == old["replies"]
        for k in NAMES:
            assert result["counts"][k] == old["counts"]["shift" + ("-erased" if "-" in k else "")]
        assert binding == bindings(pins)
        result.update(
            bindings=binding,
            begin=start,
            end=fit.energy(owner.gpus),
            restore_seconds=load_time,
            cost=fit.earlier.guard(t),
        )
        assert result["cost"]["wall_seconds"] < 5400 and result["cost"]["cgroup_peak"] <= 16 * 2**30
        root.rename(PRIVATE)
        write(FREEZE, result)
        print(sha(FREEZE), result["counts"], result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
