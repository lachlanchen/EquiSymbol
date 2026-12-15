"""Calibrate a reusable visual pointer on the original training programs only."""

from math import sqrt
from time import perf_counter
from hashlib import sha256
import sys
import numpy as np

import torch
from torch.nn import functional as F
from safetensors.torch import save, load

from radial.ilm import pointer_update as pu
from radial.ilm.refinement import DENSE, Refinement
from research import enroll_ilm_pointer as data, train_ilm_singles as src, extract_ilm_refinement as old
from research.stream_legend import read, write, sha

SEED = 8125237
HEADS = "8252793dc965a4d824f5a5c1182124291c40b7d0b9456393119433ff30e30b22"
BASE, LOCAL = data.BASE, data.LOCAL
STUDY = BASE / "fit.json"
TEMP = 2.0
RANK = 4
TAGS = dict(shared="shared", replacement="absolute", correction="relative", distilled="relative")
CODE = src.CODE + (
    "research/train_ilm_singles.py",
    "research/train_ilm_pointer.py",
    "radial/ilm/pointer_update.py",
    "radial/ilm/refinement.py",
)


def file(arm):
    if arm not in TAGS:
        raise ValueError("Which pointer?")
    return LOCAL / (arm + ".safetensors")


def bindings(panel):
    roster = data.authorize(panel)
    if not roster["qualified"]:
        raise ValueError("A complete prospective reserve is required")
    targets = old.verify(HEADS)
    prior = src.verified(old.PIN, "single")
    assert targets["bindings"]["full"] == prior["terminal"]
    return dict(
        panel=panel,
        study=data.PROTOCOL,
        accounting=sha(BASE / "batching.md"),
        earlier=old.PIN,
        base=src.WRITER,
        base_weights=prior["base_weights"],
        heads=HEADS,
        controls={k: v["sha"] for k, v in targets["files"].items()},
        code={p: sha(p) for p in CODE},
        seed=SEED,
    )


def verified(pin):
    if not __debug__ or sha(STUDY) != pin:
        raise ValueError("Need the independent training digest")
    doc = read(STUDY)
    assert bindings(doc["bindings"]["panel"]) == doc["bindings"] and set(doc["files"]) == TAGS.keys()
    for arm, item in doc["files"].items():
        f = file(arm)
        assert (
            sha(f) == item["sha"]
            and item["bytes"] == f.stat().st_size
            and item["extra"] == (385 if arm == "shared" else 2945)
        )
    assert len(doc["passes"]) == 5 and all(
        r["rows"] == 129440
        and r["actions"] == 1027331
        and r["decisions"] == doc["decisions"] + r["gate"]["added"] - r["gate"]["removed"] > 0
        for r in doc["passes"]
    )
    return doc


def project(left, right, h, k):
    return F.linear(h, left) @ F.linear(k, right).transpose(1, 2) / sqrt(DENSE)


@torch.no_grad()
def observe(model, full, x, y, views, step):
    batch = src.train.observe(x, y, views, SEED + step, mode="print", training=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mem = model.encode(batch.pixels, batch.roles)
        hidden, _ = model.decode(mem, batch.history)
    h, k = hidden.float(), mem.visible.float()
    gate = F.linear(h, full.gate, full.offset).squeeze(-1)
    enabled = (batch.event == src.singles.DRAW) & mem.cells.any(1)[:, None]
    score = gate.masked_fill(~enabled, 0)
    return h, k, score > 0, mem.cells, score


def compare(pred, gold, mask, allowed):
    """Conditional KL and direct comparisons. Empty pages contribute no terms."""
    safe = allowed | ~allowed.any(1, keepdim=True)
    x = pred.masked_fill(~safe[:, None, :], -1e30)
    y = gold.detach().masked_fill(~safe[:, None, :], -1e30)
    a = F.log_softmax(x / TEMP, dim=-1)
    b = F.log_softmax(y / TEMP, dim=-1)
    dist = ((b - a) * b.exp()).sum(-1)
    active = mask & allowed.any(1)[:, None]
    total = (dist * active).sum()
    n = active.sum()
    with torch.no_grad():
        best, choice = y.max(2)
        selected = x.argmax(2)
        margin = best - y.gather(2, selected[..., None]).squeeze(-1)
        values = torch.stack(
            [
                n,
                ((choice == selected) & active).sum(),
                total.detach(),
                (margin * active).sum(),
                ((margin > 1) & active).sum(),
            ]
        ).double()
    return total / n.clamp_min(1), values


def score_pair(h, k, allowed, active, a, b, old_scores, teacher):
    delta = project(a, b, h, k)
    return compare(old_scores + delta, teacher, active, allowed)


def product(head):
    return head.left.detach().cpu().double().T @ head.right.detach().cpu().double()


def log_stats(v):
    n, correct, delta, gap, n_large = v.tolist()
    return dict(
        active=int(n),
        winner_equal=int(correct),
        mean_kl=delta / n,
        mean_regret=gap / n,
        regret_over_one=int(n_large),
    )


def fitted_heads(model, teacher, grid):
    g, b = teacher.gate.cpu(), teacher.offset.cpu()
    u, v = pu.base(model)
    assert not any(x.requires_grad for x in model.parameters())
    shared = Refinement(g, b, u.cpu(), v.cpu())
    target = product(teacher)
    A, B = grid
    results = {}
    heads = {"shared": shared}
    for name, matrix in (("replacement", target), ("correction", target - product(shared))):
        left, right, note = pu.solve(matrix, A, B, RANK)
        heads[name] = Refinement(g, b, left, right)
        results[name] = note
    return heads, results


def save_all(heads, model):
    release = {}
    for tag, head in heads.items():
        raw = pu.encode(head, TAGS[tag])
        values = load(raw)
        path = file(tag)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(raw)
        pin = sha256(raw).hexdigest()
        saved = pu.bind(model, path, pin)
        assert sha(path) == pin and pu.encode(saved, TAGS[tag]) == raw
        release[tag] = dict(
            sha=pin, rule=TAGS[tag], bytes=len(raw), extra=sum(z.numel() for z in values.values())
        )
    return release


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
        full, small = [
            Refinement.load(old.file(k), bound["controls"][k], device) for k in ("full", "rank4")
        ]
        first, second = pu.base(model)
        moments = pu.Moments(device)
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
                test = {name: pu.bind(model, file(name), info["sha"]) for name, info in files.items()}
                test["rank4"] = small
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
                    moments.add(h, k, active, cells)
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
            assert hits == int(moments.n) + mask_audit["added"] - mask_audit["removed"]
            if order == 0:
                assert not altered.any()
            if phase == 0:
                xx, yy = moments.matrices()
                summary = save({"query": xx, "keys": yy})
                moment_pin = sha256(summary).hexdigest()
                LOCAL.mkdir(parents=True, exist_ok=True)
                with (LOCAL / "moments.safetensors").open("xb") as f:
                    f.write(summary)
                heads, diagnosis = fitted_heads(model, full, (xx, yy))
                init = heads["correction"]
                a, b = [torch.nn.Parameter(v.clone().to(device)) for v in [init.left, init.right]]
                trainable = a.numel() + b.numel()
                assert trainable == 2560
                opt = torch.optim.AdamW([a, b], lr=3 * src.rate(1, steps), weight_decay=0.0)
                print("approximation", diagnosis, flush=True)
            if phase == 3:
                assert batches == steps and all(int(opt.state[p]["step"]) == updates for p in (a, b))
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                heads["distilled"] = Refinement(
                    init.gate, init.offset, a.detach().cpu(), b.detach().cpu()
                )
                files = save_all(heads, model)
                assert files["correction"]["sha"] != files["distilled"]["sha"]
            torch.cuda.synchronize()
            progress = {k: log_stats(r) for k, r in counters.items()}
            assert all(v["active"] == hits for v in progress.values())
            if phase == 4:
                evaluation = progress
                assert set(evaluation) == set(TAGS) | {"rank4"}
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
                decisions=int(moments.n),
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
