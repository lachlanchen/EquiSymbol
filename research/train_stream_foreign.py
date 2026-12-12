"""One-card paired local-vocabulary training. Both systems see the same examples.

The only persistent trainable object is a Reader. All evaluation symbols are
out of scope here. Weights, prompt IDs and answers stay in the private tree.
"""

from __future__ import annotations
from collections import Counter
from contextlib import nullcontext
import hashlib
import math
import os
import sys
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from radial.stream_foreign import Reader
from radial.stream_foreign_decode import Decoder, Request
from radial.stream_foreign_words import FIRST
from radial.stream_local_words import Bound
from radial.stream_partner import Partner, CONTENT, OPEN, CLOSE
from radial.stream_raster import Tiles
from research.stream_legend import read, sha, write
from research.stream_foreign_material import LOCAL, PUBLIC, ARMS, INDEX, authenticate
from research.stream_foreign_features import restore, gpu, resources, LIMIT, RESULT as OBSERVATIONS
from research.stream_mixed_material import TASKS

ADMIT = PUBLIC / "preflight.json"
TRAINING = "2849e51c95a9b1a7968b1871a1a6c47ba1334c31e1c96c3c87d031dd7e26d19e"
FORMS = PUBLIC / "cpu-v2.json"
BATCH = 32
BLOCK = 4096
SEED = 417209
STEPS = 1536
CAPS = (2048, 1536, 1024)
MAX_TERMS = 320
SAMPLE = 24
EXTERNAL = "evidence/stream-v1/local-vocabulary/protocol.md"


def bindings():
    entries = [
        "radial/stream_" + k + ".py"
        for k in (
            "foreign",
            "foreign_words",
            "foreign_decode",
            "foreign_vision",
            "partner",
            "interleaved",
        )
    ]
    entries += [
        "research/stream_foreign_material.py",
        "research/stream_foreign_features.py",
        "research/train_stream_foreign.py",
        "tests/test_stream_foreign.py",
        "tests/test_train_stream_foreign.py",
        EXTERNAL,
        "evidence/stream-v1/local-vocabulary/training.md",
    ]
    return {p: sha(p) for p in entries}


def files(arm):
    if arm not in ARMS:
        raise ValueError("wrong arm")
    return PUBLIC / (arm + ".json"), LOCAL / (arm + ".safetensors")


def learn_rate(i, total):
    if not 1 <= i <= total or total <= 64:
        raise ValueError("wrong schedule")
    return 0.0006 * (i / 64 if i <= 64 else 0.55 + 0.45 * math.cos(math.pi * (i - 64) / (total - 64)))


def frame(seq):
    return hashlib.sha256(np.asarray(seq, "<u4").tobytes()).hexdigest()


class Collection:
    def __init__(self, part):
        if part not in ("fit", "dev"):
            raise ValueError("not training material")
        self.rows = np.load(LOCAL / (part + ".npy"), allow_pickle=False)
        if self.rows.dtype != INDEX or len(self.rows) != {"fit": 49152, "dev": 3072}[part]:
            raise ValueError("unexpected membership")
        self.ids = {a: np.memmap(LOCAL / (part + "." + a), "<u4", "r") for a in ARMS}
        self.pictures = np.memmap(LOCAL / (part + ".objects"), "<u4", "r")
        self.sizes = np.stack([self.rows[a + "_question"] + self.rows[a + "_answer"] - 1 for a in ARMS])
        self.width = self.sizes.max(0)
        self.cost = np.maximum(*(self.rows[k + "_answer"] for k in ARMS))
        if self.width.max() > min(CAPS) or self.cost.max() > MAX_TERMS:
            raise ValueError("outside preflight")
        self.part = part

    def record(self, j, arm):
        r = self.rows[j]
        n = int(r[arm + "_question"])
        k = int(r[arm + "_answer"])
        a = int(r[arm + "_start"])
        b = int(r["object"])
        seq = self.ids[arm][a : a + n + k].tolist()
        pool = self.pictures[b : b + int(r["distinct"])].tolist()
        return Bound(tuple(seq[:n]), tuple(seq[n:]), tuple(pool))

    def batch(self, idx, arm, bank):
        return Request.batch([self.record(i, arm) for i in idx], bank, bank.device, supervised=True)

    def order(self):
        if self.part == "dev":
            return self.width.argsort(kind="stable").reshape(-1, BATCH)
        rng = np.random.Generator(np.random.PCG64(SEED))
        idx = rng.permutation(len(self.rows)).reshape(-1, BLOCK)
        short = np.take_along_axis(idx, np.argsort(self.width[idx], axis=1, kind="stable"), axis=1)
        groups = short.reshape(-1, BATCH)
        return groups[rng.permutation(len(groups))]

    def chunks(self, group, cap):
        """Contiguous microbatches, respecting both versions' position and CE budgets."""
        start = w = t = 0
        for j, i in enumerate(group):
            d, m = int(self.width[i]), int(self.cost[i])
            if d > cap or m > MAX_TERMS:
                raise ValueError("bad microbatch limit")
            if (j - start + 1) * max(w, d) > cap or t + m > MAX_TERMS:
                yield group[start:j]
                start, w, t = j, 0, 0
            w, t = max(w, d), t + m
        if len(group) > start:
            yield group[start:]

    def plan(self, cap, updates=None):
        order = self.order()[:updates]
        if len(np.unique(order)) != order.size:
            raise ValueError("duplicated request")
        groups = [piece for row in order for piece in self.chunks(row, cap)]
        combined = np.concatenate(groups)
        if not np.array_equal(combined, order.flatten()):
            raise ValueError("changed order")
        terms = {}
        for j, k in enumerate(ARMS):
            sizes = np.array([len(v) * int(self.sizes[j, v].max()) for v in groups])
            total = int(self.rows[k + "_answer"][combined].sum())
            terms[k] = dict(
                positions=int(self.sizes[j, combined].sum()),
                padded=int(sizes.sum()),
                peak=int(sizes.max()),
                answers=total,
            )
        return dict(
            order=frame(order),
            members=len(combined),
            tasks=np.bincount(self.rows["task"][combined], minlength=len(TASKS)).tolist(),
            updates=len(order),
            pieces=len(groups),
            partition=frame([len(x) for x in groups]),
            arms=terms,
        )


def cpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.get_num_threads() != 1:
        raise ValueError("one CPU core only")
    if FORMS.exists():
        raise FileExistsError(FORMS)
    start = time.perf_counter()
    pins = bindings()
    roster = authenticate(TRAINING)
    plans = {}
    for part in ("fit", "dev"):
        data = Collection(part)
        check = Counter()
        for j, rec in enumerate(data.rows):
            a, b = [data.record(j, key) for key in ARMS]
            assert a.objects == b.objects and len(set(a.objects)) == len(a.objects) == rec["distinct"]
            for k, item in zip(ARMS, (a, b), strict=True):
                seen = [v - FIRST for v in item.prompt if v >= FIRST]
                assert len(seen) == rec["positions"] and list(dict.fromkeys(seen)) == list(
                    range(len(a.objects))
                )
                assert (
                    item.prompt[0] == OPEN
                    and item.target[-1] == CLOSE
                    and all(
                        0 <= i < CONTENT or (k == "direct" and FIRST <= i < FIRST + len(a.objects))
                        for i in item.target[:-1]
                    )
                )
                check[k] += len(item.target)
                check[k + " images"] += sum(i >= FIRST for i in item.target)
        for key in ARMS:
            c = roster["cohorts"][part]["modes"][key]
            assert c["targets"] == check[key] and c["visual_target_slots"] == check[key + " images"]
        plans[part] = {str(cap): data.plan(cap) for cap in CAPS}
        assert len(set(x["order"] for x in plans[part].values())) == 1
        print(part, plans[part][str(CAPS[0])], flush=True)
    write(
        FORMS,
        dict(
            training=TRAINING,
            bindings=pins,
            plans=plans,
            cpu_seconds=time.process_time(),
            seconds=time.perf_counter() - start,
        ),
    )
    print("cpu", sha(FORMS), flush=True)


def precision():
    return torch.autocast("cuda", dtype=torch.bfloat16) if torch.cuda.is_available() else nullcontext()


def make(model, bank, arm):
    torch.manual_seed(SEED)
    a = Reader(model.config, bank.size(1), handles=arm == "handles").to(bank.device)
    if a.learned > 2500000 or not all(p.dtype == torch.float32 for p in a.parameters()):
        raise ValueError("wrong adapter size")
    optim = torch.optim.AdamW(
        a.parameters(), lr=0.0006, betas=(0.9, 0.95), weight_decay=0.01, fused=bank.is_cuda
    )
    return a, optim


def frozen():
    net = Partner.load(Tiles.load(), device="cuda", field=False).net
    if any(p.requires_grad for p in net.parameters()):
        raise ValueError("trainable base")
    return net


def begin(observed, admission):
    if sha(FORMS) != admission or read(FORMS)["bindings"] != bindings():
        raise ValueError("wrong CPU admission")
    gpu()
    net = frozen()
    bank, record = restore(observed, "cuda")
    if record["training"] != TRAINING or not torch.isfinite(bank).all():
        raise ValueError("wrong features")
    module = net.model.language_model
    if module.embed_tokens.weight is not net.lm_head.weight:
        raise ValueError("untied model")
    cost = dict(
        total=sum(p.numel() for p in net.parameters()),
        visual=sum(p.numel() for p in net.model.visual.parameters()),
        linguistic=sum(p.numel() for p in module.parameters()),
        handwriting=record["parameters"]["reader"],
        width=bank.size(1),
        feature_elements=bank.numel(),
        torch=str(torch.__version__),
    )
    return module, bank, cost


def step(a, opt, language, data, group, bank, arm, lr, cap, diagnose=False):
    opt.zero_grad(set_to_none=True)
    parts = []
    for ids in data.chunks(group, cap):
        batch = data.batch(ids, arm, bank)
        with precision():
            loss = batch.loss(language, a)
            obj = loss.sum() / len(group)
        obj.backward()
        parts.append(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0, error_if_nonfinite=True)
    if diagnose:
        if any(p.grad is not None or p.requires_grad for p in language.parameters()):
            raise ArithmeticError("base changed")
        if any(p.grad is None for p in a.parameters()):
            raise ArithmeticError("unused parameter")
        if not norm > 0 or a.project[0].weight.grad.norm().item() == 0:
            raise ArithmeticError("no image gradient")
    opt.param_groups[0]["lr"] = lr
    opt.step()
    return torch.cat(parts), norm


@torch.inference_mode()
def cost(language, a, data, bank, arm, cap):
    values = torch.empty(len(data.rows), device=bank.device)
    hits = torch.empty(len(data.rows), device=bank.device)
    used = 0
    a.eval()
    for group in data.order():
        for sel in data.chunks(group, cap):
            batch = data.batch(sel, arm, bank)
            with precision():
                losses, _, (ids, _) = batch.loss(language, a, details=True, use_field=not a.handles)
            same = (ids == batch.target).float()
            assigned = same.new_zeros(len(sel)).scatter_add_(0, batch.owner, same)
            target = torch.as_tensor(sel, device=bank.device)
            values[target] = losses
            hits[target] = assigned / batch.terms
            used += len(sel)
    if not torch.isfinite(values).all() or used != len(data.rows):
        raise ArithmeticError("incomplete development score")
    out = values.cpu().numpy()
    z = hits.cpu().numpy()
    return {
        task: dict(
            examples=int((data.rows["task"] == i).sum()),
            mean_nats=float(out[data.rows["task"] == i].mean()),
            accuracy=float(z[data.rows["task"] == i].mean()),
        )
        for i, task in enumerate(TASKS)
    }


def normcheck(a, b):
    a, b = a.float(), b.float()
    return dict(
        max_abs=float((a - b).abs().amax().item()),
        relative=float((a - b).norm().item() / max(1e-12, b.norm().item())),
        min_cos=float(F.cosine_similarity(a, b).min().item()),
    )


@torch.inference_mode()
def diagnosis(language, reader, data, bank, arm):
    # No development selection. Use the first two examples in each
    # training task, with every target masked off from the cached prefill.
    positions = np.concatenate([np.flatnonzero(data.rows["task"] == t)[:2] for t in range(len(TASKS))])
    records = [data.record(j, arm) for j in positions]
    reader.eval()
    one = records[0]
    text = torch.tensor([[v for v in one.prompt if v < FIRST]], device=bank.device)
    p = language(input_ids=text, use_cache=False).last_hidden_state
    r = reader.states(language, text, disabled=True)
    disabled = normcheck(r.flatten(0, 1), p.flatten(0, 1))
    if disabled["relative"] > 0.03 or disabled["min_cos"] < 0.99:
        raise ArithmeticError(("disabled path drift", disabled))
    errors = []
    all_steps = 0
    changed = 0
    max_field = 0.0
    interventions = 0
    probe = []
    for i in range(0, len(records), 2):
        subs = records[i : i + 2]
        true = Request.batch(subs, bank, bank.device, supervised=True)
        pref = Request.batch(subs, bank, bank.device)
        cache = {}
        with precision():
            state = reader.states(language, true.ids, true.local)
            truth = reader.keys(state, true.local)
            allout = reader.score(language, state[true.owner, true.index], truth, owner=true.owner)
            full_choice = allout.best()[0]
            if truth is not None:
                flat = reader.keys(state, true.local, use_field=False)
                other = reader.score(language, state[true.owner, true.index], flat, owner=true.owner)
                valid = true.local.present[true.owner]
                difference = (other.slots - allout.slots)[valid]
                max_field = max(max_field, float(difference.abs().max()))
                # Add 1.5 nats to just one occurrence, then project back.
                rebound = reader.score(
                    language,
                    state[true.owner, true.index],
                    truth,
                    owner=true.owner,
                    edit=lambda value: value + 1.5 * truth.basis[0],
                )
                expect = allout.slots.clone()
                expect[:, 0] += 1.5
                max_field = max(max_field, float((rebound.slots - expect)[valid].abs().max()))
                interventions += len(rebound.slots)
                del flat, rebound, other
            del allout
            z = reader.states(language, pref.ids, pref.local, cache=cache)
            keys = reader.keys(z, pref.local)
            b = torch.arange(len(subs), device=bank.device)
            h = z[b, pref.length - 1]
            cap = min(6, max(len(q.target) for q in subs))
            w = pref.ids.size(1)
            steps = torch.arange(w + cap, device=bank.device)
            mask = ((steps[None, :] < pref.length[:, None]) | (steps[None, :] >= w))[:, None, None]
            start = true.terms.cumsum(0) - true.terms
            for t in range(cap):
                active = true.terms > t
                answers = reader.score(language, h, keys)
                expect = state[b[active], (pref.length - 1 + t)[active]]
                errors.append(normcheck(h[active], expect))
                choice = answers.best()[0]
                changed += int((choice[active] != full_choice[start[active] + t]).sum())
                all_steps += int(active.sum())
                if t + 1 == cap:
                    break
                ids = torch.full_like(b, CLOSE)
                ids[active] = true.target[start[active] + t]
                h = reader.states(
                    language,
                    ids[:, None],
                    pref.local,
                    cache=cache,
                    steps=pref.length + t,
                    visible=mask[..., : w + t + 1],
                )[:, 0]
            results = Decoder(language, reader).generate(pref, 4)
            if len(results) != 2:
                raise RuntimeError("incomplete free decoding")
            probe.extend(results)
    worst = max(e["relative"] for e in errors)
    angle = min(e["min_cos"] for e in errors)
    if max_field > 2e-3 or worst > 0.18 or angle < 0.92:
        raise ArithmeticError(("continuation drift", max_field, worst, angle))
    return dict(
        disabled=disabled,
        cache=dict(
            changed=changed,
            total=all_steps,
            relative=worst,
            minimum_cosine=angle,
            max_abs=max(e["max_abs"] for e in errors),
        ),
        field_max_abs=max_field,
        interventions=interventions,
        greedy=[frame(row) for row in probe],
        records=len(probe),
    )


def experiment(language, data, bank, arm, cap):
    torch.cuda.reset_peak_memory_stats()
    a, opt = make(language, bank, arm)
    initial = a.project[0].weight.detach().clone()
    order = data.order()
    sample = np.linspace(0, len(order) - 1, SAMPLE, dtype=int)
    # Include an update containing the longest supplied sequence and the
    # most heavily supervised update in the resource check.
    long = np.argmax(data.width[order].max(1))
    most = np.argmax(data.cost[order].astype("i8").sum(1))
    for i in [long, most]:
        step(a, opt, language, data, order[i], bank, arm, learn_rate(1, STEPS), cap, True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    for i, j in enumerate(sample, 3):
        cost_, norm = step(a, opt, language, data, order[j], bank, arm, learn_rate(i, STEPS), cap)
        losses.append(torch.stack((cost_.mean(), norm)))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    logs = torch.stack(losses).cpu().numpy()
    if torch.equal(a.project[0].weight, initial) or not np.isfinite(logs).all():
        raise RuntimeError("no usable step")
    bridge = diagnosis(language, a, data, bank, arm)
    allocation = torch.cuda.max_memory_allocated()
    if allocation > LIMIT:
        raise RuntimeError("allocation budget")
    return dict(
        cap=cap,
        parameters=a.learned,
        peak=allocation,
        seconds=elapsed,
        timed=len(sample),
        exercises=[int(long), int(most)] + sample.tolist(),
        projected_seconds=elapsed * (STEPS + STEPS / 8) / len(sample) + 90,
        worst_norm=float(logs[:, 1].max()),
        checks=bridge,
    )


def preflight(observed, cpu_record):
    import gc

    if ADMIT.exists():
        raise FileExistsError(ADMIT)
    start = time.perf_counter()
    language, bank, base = begin(observed, cpu_record)
    pins = bindings()
    data = Collection("fit")
    rejects = []
    for cap in CAPS:
        plans = {}
        try:
            for arm in ARMS:
                plans[arm] = experiment(language, data, bank, arm, cap)
                torch.cuda.empty_cache()
                print("trial", arm, plans[arm], flush=True)
        except torch.cuda.OutOfMemoryError:
            rejects.append(dict(cap=cap, arm=arm, peak=torch.cuda.max_memory_allocated()))
            print("memory limit", rejects[-1], flush=True)
        else:
            break
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise RuntimeError(("no schedule admitted", rejects))
    estimate = max(z["projected_seconds"] for z in plans.values())
    factor = next((n for n in (1, 2, 4, 8, 16) if estimate / n <= 9900), None)
    if factor is None:
        raise RuntimeError(("too slow", estimate))
    schedule = data.plan(cap, STEPS // factor)
    if bindings() != pins:
        raise RuntimeError("preflight inputs changed")
    write(
        ADMIT,
        dict(
            observations=observed,
            cpu=cpu_record,
            training=TRAINING,
            measurements=plans,
            configuration=base,
            rejected=rejects,
            projected=estimate,
            factor=factor,
            cap=cap,
            plan=schedule,
            seed=SEED,
            bindings=pins,
            resources=resources(start),
        ),
    )
    print("passed", sha(ADMIT), estimate, cap, factor, flush=True)


def auth(pin):
    if sha(ADMIT) != pin:
        raise ValueError("wrong accelerator admission")
    h = read(ADMIT)
    if (
        h["bindings"] != bindings()
        or h["cpu"] != sha(FORMS)
        or h["observations"] != sha(OBSERVATIONS)
        or h["training"] != TRAINING
        or h["seed"] != SEED
        or set(h["measurements"]) != set(ARMS)
    ):
        raise ValueError("training conditions changed")
    return h


def fit(arm, pin):
    info, path = files(arm)
    if info.exists() or path.exists():
        raise FileExistsError(info)
    start = time.perf_counter()
    config = auth(pin)
    language, bank, base = begin(config["observations"], config["cpu"])
    if base != config["configuration"]:
        raise ValueError("incompatible accelerator")
    a, opt = make(language, bank, arm)
    if a.learned != config["measurements"][arm]["parameters"]:
        raise ValueError("parameter drift")
    data = Collection("fit")
    cap = config["cap"]
    steps = STEPS // config["factor"]
    if data.plan(cap, steps) != config["plan"]:
        raise ValueError("schedule drift")
    order = data.order()[:steps]
    start_fit = time.perf_counter()
    left = 0
    hist = []
    window = []
    totals = torch.zeros(len(TASKS), device=bank.device)
    for i, group in enumerate(order, 1):
        lr = learn_rate(i, steps)
        av, norm = step(a, opt, language, data, group, bank, arm, lr, cap, diagnose=i in (1, steps))
        kind = torch.tensor(data.rows["task"][group].tolist(), device=bank.device, dtype=torch.long)
        totals.scatter_add_(0, kind, av)
        window.append(torch.stack((av.mean(), norm)))
        if i % 32 == 0 or i == steps:
            values = torch.stack(window).cpu().numpy()
            if not np.isfinite(values).all():
                raise ArithmeticError("nonfinite training")
            rec = dict(
                step=i,
                examples=(i - left) * BATCH,
                lr=lr,
                nats=float(values[:, 0].mean()),
                norm_max=float(values[:, 1].max()),
                elapsed=time.perf_counter() - start_fit,
                allocated=torch.cuda.max_memory_allocated(),
            )
            hist.append(rec)
            print("step", arm, rec, flush=True)
            left = i
            window = []
    torch.cuda.synchronize()
    learn = time.perf_counter() - start_fit
    if any(p.grad is not None for p in language.parameters()):
        raise ArithmeticError("base trained")
    a.eval()
    save_file(a.state_dict(), str(path), metadata=dict(admission=pin, mode=arm))
    file_hash = sha(path)
    restored, _ = make(language, bank, arm)
    restored.load_state_dict(load_file(str(path)))
    if any(not torch.equal(v, restored.state_dict()[k]) for k, v in a.state_dict().items()):
        raise ValueError("state did not round-trip")
    stage = time.perf_counter()
    bridge = diagnosis(language, restored, data, bank, arm)
    development = cost(language, restored, Collection("dev"), bank, arm, cap)
    torch.cuda.synchronize()
    check = time.perf_counter() - stage
    stats = resources(start)
    if stats["allocated"] > LIMIT or stats["swap"] or sha(path) != file_hash or auth(pin) != config:
        raise RuntimeError("fit release invalid")
    write(
        info,
        dict(
            arm=arm,
            base=base,
            seed=SEED,
            observations=config["observations"],
            preflight=pin,
            training=TRAINING,
            plan=config["plan"],
            tasks=list(TASKS),
            cpu=config["cpu"],
            updates=steps,
            epoch_nats=(totals.cpu().numpy() / np.maximum(config["plan"]["tasks"], 1)).tolist(),
            weights=file_hash,
            bytes=path.stat().st_size,
            parameters=a.learned,
            fit_seconds=learn,
            checks_seconds=check,
            reference=development,
            checks=bridge,
            trace=hist,
            resources=stats,
            bindings=bindings(),
        ),
    )
    print("terminal", arm, sha(info), file_hash, stats, development, flush=True)


def resume_reader(arm, pin, language, device):
    info, path = files(arm)
    if sha(info) != pin:
        raise ValueError("wrong training terminal")
    h = read(info)
    pre = auth(h["preflight"])
    if (
        h["arm"] != arm
        or h["weights"] != sha(path)
        or h["plan"] != pre["plan"]
        or h["bindings"] != bindings()
    ):
        raise ValueError("wrong fitted weights")
    trained = Reader(language.config, h["base"]["width"], handles=arm == "handles")
    trained.load_state_dict(load_file(str(path)), strict=True)
    if h["parameters"] != trained.learned:
        raise ValueError("wrong checkpoint size")
    return trained.eval().to(device), h


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "cpu" and not rest:
        cpu()
    elif command == "preflight" and len(rest) == 2:
        preflight(*rest)
    elif command in ARMS and len(rest) == 1:
        fit(command, *rest)
    else:
        raise SystemExit("expected cpu, preflight OBSERVATIONS_SHA CPU_SHA, or ARM PREFLIGHT_SHA")
