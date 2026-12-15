"""Fit the largest residual allowed by the declared extra-parameter budget."""

from time import perf_counter
from hashlib import sha256
import sys
import numpy as np
import torch
from safetensors.torch import load
from radial.ilm import pointer_update as pu, residual
from radial.ilm.refinement import Refinement
from research import (
    train_ilm_pointer as prior_fit,
    train_ilm_singles as src,
    extract_ilm_refinement as old,
)
from research.train_ilm_pointer import (
    SEED,
    TEMP,
    product,
    log_stats,
    observe,
    compare,
    project,
    score_pair,
)
from research.pointer_width import enroll as data
from research.stream_legend import read, write, sha

BASE, LOCAL = data.BASE, data.LOCAL
STUDY = BASE / "fit.json"
PREV = "6b3f76948422ed7897ef5c1c8be166002ec9ed3db79d4a943bfb1f1757ad07aa"
MATRIX = prior_fit.LOCAL / "moments.safetensors"
BUDGET = residual.FULL // 10
RANK = residual.rank_for(BUDGET)
TAGS = ("initial", "distilled")
CODE = prior_fit.CODE + ("research/pointer_width/train.py", "radial/ilm/residual.py")


def file(arm):
    if arm not in TAGS:
        raise ValueError("Unknown correction")
    return LOCAL / (arm + ".safetensors")


def bindings(panel):
    if not data.authorize(panel)["qualified"]:
        raise ValueError("Incomplete panel")
    previous = prior_fit.verified(PREV)
    assert previous["moments"] == sha(MATRIX)
    return dict(
        panel=panel,
        study=data.PROTOCOL,
        earlier=PREV,
        original=previous["bindings"]["controls"]["full"],
        narrow=previous["files"]["distilled"]["sha"],
        moments=previous["moments"],
        code={p: sha(p) for p in CODE},
        seed=SEED,
    )


def verified(pin):
    if not __debug__ or not pin or sha(STUDY) != pin:
        raise ValueError("Need externally signed terminal weights")
    doc = read(STUDY)
    assert doc["bindings"] == bindings(doc["bindings"]["panel"])
    assert (
        doc["trainable"] == 7680
        and doc["updates"] == 4232
        and doc["batches"] == 4263
        and doc["temperature"] == 2
    )
    assert tuple(doc["files"]) == TAGS
    for k, v in doc["files"].items():
        assert v["extra"] == 8065 and v["sha"] == sha(file(k)) and v["bytes"] == file(k).stat().st_size
    assert doc["moments"] == doc["bindings"]["moments"]
    reference = prior_fit.verified(PREV)
    for actual, orig in zip(doc["passes"], reference["passes"], strict=True):
        assert all(
            actual[f] == orig[f]
            for f in ("phase", "order", "rows", "decisions", "actions", "gate", "updates")
        )
    return doc


def init_heads(model, teacher):
    values = load(MATRIX.read_bytes())
    first, second = pu.base(model)
    target = product(teacher) - first.cpu().double().T @ second.cpu().double()
    lft, rgt, diagnosis = pu.solve(target, values["query"], values["keys"], rank=RANK)
    return Refinement(teacher.gate.cpu(), teacher.offset.cpu(), lft, rgt), diagnosis


def save_all(heads, model):
    assert tuple(heads) == TAGS
    files = {}
    LOCAL.mkdir(parents=True, exist_ok=True)
    for tag, head in heads.items():
        blob = residual.archive(head)
        digest = sha256(blob).hexdigest()
        path = file(tag)
        with path.open("xb") as f:
            f.write(blob)
        actual = residual.bind(model, path, digest, budget=BUDGET)
        assert actual.export() == blob and actual.count == 8065
        files[tag] = dict(sha=digest, rule="residual", extra=actual.count, bytes=len(blob))
    return files


def main(panel):
    start = perf_counter()
    if STUDY.exists() or any(file(k).exists() for k in TAGS):
        raise FileExistsError(STUDY)
    bound = bindings(panel)
    prior = read(src.files("single")[0])
    assets = src.train_assets()
    assert assets == prior["assets"]
    archive, table, index = src.books.load()
    stat, _ = archive.pack(table)
    assert len(stat) == len(index) == 129440 and archive.binary == prior["compiler"]
    plans = [src.buckets(stat, i) for i in range(3)]
    steps = sum(len(t) for t in plans)
    orders = [src.digest(s) for s in plans]
    assert orders == [s["order"] for s in prior["passes"]] and steps == 4263
    with src.job(0.70) as gpu:
        assert gpu.world == 1
        energy = src.energy(gpu.gpus)
        torch.manual_seed(SEED)
        device = gpu.device
        views = src.train.add_views(device)
        writer = src.pen.Writer.load(src.WRITER, device=device)
        assert writer.spec["selected"]["weights"] == prior["base_weights"]
        model = writer.model.eval().requires_grad_(False)
        fingerprints = src.frozen(model), sha256(src.singles.exported(model)).hexdigest()
        assert fingerprints == (prior["untouched"], prior["initial"])
        full = Refinement.load(old.file("full"), bound["original"], device)
        first, second = pu.base(model)
        small = pu.bind(model, prior_fit.file("distilled"), bound["narrow"])
        history = prior_fit.verified(PREV)
        moment_pin = sha(MATRIX)
        assert RANK == 12 and moment_pin == bound["moments"]
        torch.cuda.synchronize()
        ready = perf_counter()
        passes = []
        batches = updates = 0
        trainable = 0
        evaluation = {}
        files = {}
        a = b = opt = None
        sizes = stat[:, 0].astype("int64")
        begin = sizes.cumsum() - sizes
        assert sizes.sum() == 1027331
        initial_scores = None
        for phase, order in enumerate([0, 0, 1, 2, 0]):
            tick = perf_counter()
            samples = hits = changes = 0
            visited = np.zeros(len(index), dtype=bool)
            scores = np.full(sizes.sum(), np.nan, dtype=np.float32)
            counters = {}
            if phase == 4:
                test = {
                    name: residual.bind(model, file(name), info["sha"], budget=BUDGET)
                    for name, info in files.items()
                }
                test["narrow"] = small
            for j, (s, t, ids) in enumerate(plans[order]):
                x, y = archive.pack(table[ids], s, t)
                h, k, active, cells, scores0 = observe(model, full, x, y, views, j)
                assert not visited[ids].any() and len(np.unique(ids)) == len(ids)
                visited[ids] = True
                js = np.arange(t, dtype=np.int64)[None, :]
                index0 = begin[ids, None] + js
                keep = js < sizes[ids, None]
                assert np.array_equal(keep, y[:, :, 0] != src.singles.IGNORE)
                scores[index0[keep]] = scores0.cpu().numpy()[keep]
                samples += len(ids)
                n = int(active.sum())
                hits += n
                if phase == 0:
                    continue  # independently reproduce every canonical gate before fitting
                elif phase == 4:
                    if n:
                        with torch.no_grad():
                            teacher = project(full.left, full.right, h, k)
                            for method, head in test.items():
                                estimated = head.logits(h, k)[1]
                                _, vals = compare(estimated, teacher, active, cells)
                                counters[method] = counters.get(method, 0) + vals
                else:
                    batches += 1
                    if n:
                        assert opt is not None and a is not None and b is not None
                        teacher = project(full.left, full.right, h, k)
                        old_scores = project(first, second, h, k)
                        opt.zero_grad(set_to_none=True)
                        opt.param_groups[0]["lr"] = 3 * src.rate(batches, steps)
                        loss, vals = score_pair(h, k, cells, active, a, b, old_scores, teacher)
                        loss.backward()
                        norm = torch.nn.utils.clip_grad_norm_([a, b], 1.0, error_if_nonfinite=True)
                        assert loss.isfinite() and norm.isfinite()
                        opt.step()
                        changes += 1
                        updates += 1
                        counters["distilled"] = counters.get("distilled", 0) + vals
                if (j + 1) % 400 == 0:
                    print(
                        "progress",
                        phase,
                        j + 1,
                        samples,
                        hits,
                        round(perf_counter() - tick, 2),
                        flush=True,
                    )
            assert samples == len(index) and visited.all()
            assert np.isfinite(scores).all() and hits == int((scores > 0).sum()) > 0
            if initial_scores is None:
                initial_scores = scores
            added = (scores > 0) & (initial_scores <= 0)
            removed = (scores <= 0) & (initial_scores > 0)
            altered = added | removed
            mask_audit = dict(
                added=int(added.sum()),
                removed=int(removed.sum()),
                largest_change=float(np.abs(scores - initial_scores).max()),
                largest_flip_margin=float(np.abs(initial_scores[altered]).max(initial=0)),
                mask=sha256(np.packbits(scores > 0).tobytes()).hexdigest(),
                scores=sha256(scores.tobytes()).hexdigest(),
            )
            print("training gate", phase, samples, hits, mask_audit, flush=True)
            assert (
                hits == history["passes"][phase]["decisions"]
                and mask_audit == history["passes"][phase]["gate"]
            )
            if order == 0:
                assert not altered.any()
            if phase == 0:
                init, details = init_heads(model, full)
                heads = {"initial": init}
                diagnosis = {"initial": details}
                a, b = [torch.nn.Parameter(v.clone().to(device)) for v in [init.left, init.right]]
                trainable = a.numel() + b.numel()
                assert trainable == 7680
                opt = torch.optim.AdamW([a, b], lr=3 * src.rate(1, steps), weight_decay=0.0)
                print("approximation", diagnosis, flush=True)
            if phase == 3:
                assert batches == steps and all(int(opt.state[p]["step"]) == updates for p in (a, b))
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                heads["distilled"] = Refinement(
                    init.gate, init.offset, a.detach().cpu(), b.detach().cpu()
                )
                files = save_all(heads, model)
                assert files["initial"]["sha"] != files["distilled"]["sha"]
            torch.cuda.synchronize()
            progress = {k: log_stats(r) for k, r in counters.items()}
            assert all(v["active"] == hits for v in progress.values())
            if phase == 4:
                evaluation = progress
                assert set(evaluation) == set(TAGS) | {"narrow"}
            passes.append(
                dict(
                    phase=phase,
                    order=orders[order],
                    rows=samples,
                    decisions=hits,
                    actions=len(scores),
                    gate=mask_audit,
                    stats=progress,
                    updates=changes,
                    seconds=perf_counter() - tick,
                )
            )
            print("done", passes[-1], flush=True)
        fit = src.resources(ready)
        assert fingerprints == (src.frozen(model), sha256(src.singles.exported(model)).hexdigest())
        assert bound == bindings(panel)
        energy_after = src.energy(gpu.gpus)
        cost = src.resources(start)
        assert (
            not cost["swap"]
            and cost["wall_seconds"] < 10800
            and cost["allocated"] < 18 * 2**30
            and cost["cgroup_peak"] <= 16 * 2**30
        )
        write(
            STUDY,
            dict(
                bindings=bound,
                assets=assets,
                compiler=archive.binary,
                passes=passes,
                decisions=history["decisions"],
                moments=moment_pin,
                approximation=diagnosis,
                updates=updates,
                batches=batches,
                trainable=trainable,
                temperature=TEMP,
                device=gpu.usage(),
                board=[energy, energy_after],
                cost=cost,
                measured=fit,
                files=files,
                train_only=evaluation,
            ),
        )
        verified(sha(STUDY))
        print("terminal", sha(STUDY), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
