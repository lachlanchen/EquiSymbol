"""CPU consistency checks for a complete three-arm continuation or forecast run.

In training no output is repaired. This audit reads the resulting frozen
programs, recovery point and terminal tensors and makes no gradient step.
"""

from __future__ import annotations

from hashlib import sha256
from math import isclose, isfinite
from time import perf_counter
import sys
import numpy as np
from safetensors.torch import load_file
import torch

from research.glyph_law import inputs as data, fit
from research.glyph_law.future import engine as extra, fit as future
from research.stream_legend import read, sha, write

RULE = "abdff252e07eb29adddec55419fcc1f7b7abe8dcc5e2c72e1112b4575379ed6d"
PUBLIC = data.PUBLIC / "account"
LOCAL = data.LOCAL / "account"
COUNTS = LOCAL / "presentations.npy"
COLUMNS = (
    "draw",
    "return",
    "halt",
    "lookup",
    "field",
    "ignore",
    "eligible",
    "rotatable",
    "requests",
    "illustrated",
)
CONTRACT = ("repeat", "dense", "shared")
FUTURE = ("detached", "displaced", "ahead")


def recount(program, ghost, illustrated):
    e = program[..., 0].astype(np.int64)
    assert e.ndim == 2 and 0 <= e.min() <= e.max() <= 5
    # A row has one run of real actions and perhaps trailing ignored actions.
    sizes = np.sum(e != 5, axis=1)
    assert np.array_equal(e != 5, np.arange(e.shape[1]) < sizes[:, None])
    assert np.count_nonzero(sizes == 0) == int(ghost)
    assert not ghost or sizes[-1] == 0
    positions = np.maximum(0, sizes - 8)
    n = len(sizes) - int(ghost)
    return np.array(
        [
            *np.bincount(e.ravel(), minlength=6),
            np.sum(positions),
            np.sum(positions) - np.count_nonzero(positions == 1),
            n,
            n if illustrated else 0,
        ],
        dtype=np.int64,
    )


def occurrences(plan):
    collection = data.sched.Archive()
    result = np.zeros((len(plan.batch), len(COLUMNS)), dtype=np.int64)
    for k, r in enumerate(plan.batch):
        for lane in (0, 1):
            _, program = collection.pack(plan, k, lane)
            pad = lane == 1 and (int(r["n"]) % 2 == 1)
            result[k] += recount(program, pad, bool(r["method"]))
        assert result[k, :5].sum() == int(r["active"]) and result[k, 8] == int(r["n"])
        if k % 8192 == 0:
            print("recount", k, flush=True)
    return result


def journal(card, curve, observed, *, forecast):
    assert all(len(row) == len(COLUMNS) for row in observed)
    displaced = card["arm"] == "displaced"
    n = 0
    fields = ("updates", "active", "draws", "clip_events", "seconds")
    if forecast:
        fields += ("eligible", "moved", "predictor_clip_events")
    for row in curve:
        stop = n + row["updates"]
        assert stop == row["step"] and 0 < row["updates"] <= 128
        count = observed[n:stop].sum(axis=0)
        assert 0 < row["active"] == count[:5].sum()
        assert row["draws"] == count[0]
        assert 0 <= row["clip_events"] <= row["updates"]
        assert isfinite(row["norm_max"]) and isfinite(row["mean"])
        assert isclose(row["mean"], row["sum_loss"] / row["active"], rel_tol=1e-6)
        assert isfinite(row["seconds"]) and row["seconds"] > 0
        if forecast:
            assert row["eligible"] == count[6] and row["moved"] == (count[7] if displaced else 0)
            assert 0 <= row["predictor_clip_events"] <= row["updates"]
            assert isfinite(row["predictor_norm_max"])
            assert isclose(row["weighted"], (row["sum_loss"] + row["distance"] / 2) / row["active"])
            if row["eligible"]:
                assert isclose(row["cosine"], 1 - row["distance"] / row["eligible"], abs_tol=1e-12)
            else:
                assert row["cosine"] is None
        n = stop
    assert n == len(observed)
    assert all(card[k] == sum(c[k] for c in curve) for k in fields)
    assert card["checked_pixels"] == (None if card["arm"] == "repeat" else int(observed[:, 0].sum()))
    audit = dict(
        reports=len(curve), max_norm=max(c["norm_max"] for c in curve), block_seconds=card["seconds"]
    )
    if forecast:

        def mean(chunks):
            return 1 - sum(c["distance"] for c in chunks) / sum(c["eligible"] for c in chunks)

        audit.update(cosine=mean(curve), first=mean(curve[:10]), last=mean(curve[-10:]))
    return audit


def groups(state, updates, forecast, arm):
    keys = state["state"]
    seen = set()
    result = {}
    peak = (
        {"page": 0.000015, "decoder": 0.00009, "paint": 0.00018, "predict": 0.0005}
        if forecast
        else {"page": 0.000025, "decoder": 0.00015, "paint": 0.00003 if arm == "repeat" else 0.001}
    )
    tensors = 0
    for group in state["param_groups"]:
        kind = group["kind"]
        assert isclose(group["lr"], peak[kind] * 0.08, rel_tol=1e-8)
        assert group["betas"] == (0.9, 0.95) and group["eps"] == 1e-8
        for k in group["params"]:
            assert k not in seen
            seen.add(k)
            moment = keys[k]
            assert int(moment["step"].item()) == updates
            mu, v = moment["exp_avg"], moment["exp_avg_sq"]
            assert mu.shape == v.shape and torch.isfinite(mu).all() and torch.isfinite(v).all()
            assert v.min() >= 0 and group["weight_decay"] == (0.08 if mu.ndim >= 2 else 0.0)
            result[kind] = result.get(kind, 0) + mu.numel()
            tensors += 1
    assert seen == set(keys) and set(result) == set(peak)
    return dict(state_lengths=result, tensors=tensors, updates=updates)


def digest(state):
    h = sha256()
    for key, v in state.items():
        assert v.is_floating_point() and torch.isfinite(v).all()
        h.update(key.encode())
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def verify_card(host, arm, signature, obs, forecast):
    pub = host.PUBLIC / arm
    local = host.LOCAL / arm
    assert sha(pub / "fit.json") == signature
    card = read(pub / "fit.json")
    auth = future.contract(arm, card["trial"]) if forecast else fit.contract(arm)
    assert all(card[k] == v for k, v in auth.items())
    assert sha(pub / "curve.json") == card["curve"]
    curve = read(pub / "curve.json")
    checked = journal(card, curve, obs, forecast=forecast)
    pointer = local / "cursor.json"
    assert sha(pointer) == card["cursor"]
    cursor = read(pointer)
    assert cursor["arm"] == arm and cursor["done"] == card["updates"]
    slot = local / f"state{cursor['slot']}.pt"
    assert sha(slot) == cursor["state"]
    raw = torch.load(slot, weights_only=True, map_location="cpu", mmap=True)
    assert raw["auth"] == auth and raw["history"]["curve"] == curve
    assert raw["history"]["done"] == len(obs)
    state = raw["net"]
    if forecast:
        latent = {k[8:]: v for k, v in state.items() if k.startswith("predict.")}
        assert digest(latent) == card["predictor"]["state"]
        state = {k[8:]: v for k, v in state.items() if k.startswith("student.")}
        assert len(latent) + len(state) == len(raw["net"])
    path = local / "writer.safetensors"
    assert sha(path) == card["weights"]
    body = load_file(str(path))
    assert set(body) == set(state)
    for name, a in state.items():
        assert body[name].dtype == a.dtype and torch.equal(a, body[name])
    assert card["variant"]["state"] == digest(state)
    opt = groups(raw["opt"], len(obs), forecast, arm)
    lengths = opt["state_lengths"]
    assert lengths["paint"] == card["variant"]["paint"]
    assert lengths["page"] + lengths["decoder"] == card["variant"]["backbone"] == 54_489_798
    assert sum(lengths.values()) == card["variant"]["parameters"] + (296064 if forecast else 0)
    assert len(card["sessions"]) == len(raw["history"]["sessions"])
    after = 0
    log = []
    for live, saved in zip(card["sessions"], raw["history"]["sessions"], strict=True):
        assert live["after"] == after
        assert all(live[k] == saved[k] for k in ("after", "until", "start", "invocation", "cursor"))
        after = live["until"]
        cost = live["cost"]
        assert not cost["swap"] and cost["allocated"] <= 19 * 2**30 and cost["cgroup_peak"] <= 20 * 2**30
        assert cost["wall_seconds"] >= saved["cost"]["wall_seconds"]
        joules = None
        a, b = live["start"].get("boards"), live["end"].get("boards")
        if a and b and a[0]["uuid"] == b[0]["uuid"]:
            j = b[0]["millijoules"] - a[0]["millijoules"]
            if j >= 0:
                joules = j / 1000
        assert joules == live["board_joules"]
        log.append(
            dict(
                updates=after - live["after"],
                seconds=cost["wall_seconds"],
                joules=joules,
                allocated=cost["allocated"],
                cgroup_peak=cost["cgroup_peak"],
            )
        )
    assert after == len(obs)
    elapsed = sum(r["seconds"] for r in log)
    assert 0 < card["seconds"] <= elapsed <= 14400
    return dict(
        fit=signature,
        weights=card["weights"],
        bytes=path.stat().st_size,
        writer=len(body),
        phase=checked,
        snapshot=cursor["state"],
        optimizer=opt,
        sessions=log,
        seconds=elapsed,
        joules=None if any(r["joules"] is None for r in log) else sum(r["joules"] for r in log),
        rate=card["active"] / elapsed,
    )


def main(mode, *pins):
    start = perf_counter()
    assert sha(PUBLIC / "protocol.md") == RULE
    dest = PUBLIC / (mode + ".json")
    if mode not in ("base", "future") or dest.exists():
        raise ValueError("Choose a fresh registered release")
    forecast = mode == "future"
    parent = None
    if forecast:
        parent, *pins = pins
        assert sha(PUBLIC / "base.json") == parent
    host = extra if forecast else data
    signed = dict(zip(FUTURE if forecast else CONTRACT, pins, strict=True))
    assert all(sha(host.PUBLIC / n / "fit.json") == v for n, v in signed.items())
    cg = data.bounds(8, False)
    data.authenticate()
    plan = data.sched.stages()[0]
    assert len(plan.batch) == 45147
    if not forecast:
        cells = occurrences(plan)
        LOCAL.mkdir(exist_ok=True, parents=True)
        if COUNTS.exists():
            assert np.array_equal(cells, np.load(COUNTS, allow_pickle=False))
        else:
            np.save(COUNTS, cells, allow_pickle=False)
    else:
        previous = read(PUBLIC / "base.json")
        assert sha(COUNTS) == previous["counts"] and previous["protocol"] == RULE
        cells = np.load(COUNTS, allow_pickle=False)
    nr = read(host.PUBLIC / next(iter(signed)) / "fit.json")["updates"]
    assert nr in ((15049, 30098, 45147) if forecast else (45147,))
    seed = 8125931 if forecast else 8125901
    order = np.random.Generator(np.random.PCG64(seed)).permutation(45147)[:nr]
    observed = cells[order]
    counters = dict(zip(COLUMNS, map(int, observed.sum(axis=0)), strict=True))
    h = sha256(plan.rows.tobytes())
    h.update(plan.batch[order].tobytes())
    selected = plan.subset(order).describe()
    assert (
        selected["actions"] == int(observed[:, :5].sum())
        and selected["requests"] == counters["requests"]
    )
    assert selected["action_capacity"] == int(observed[:, :6].sum())
    if nr == 45147:
        assert (
            selected["actions"] == 634132504
            and selected["requests"] == 8396580
            and counters["draw"] == 564935430
        )
    results = {}
    for arm, pin in signed.items():
        card = read(host.PUBLIC / arm / "fit.json")
        assert card["order"] == h.hexdigest() == card["schedule"]["ordered"]
        assert all(card["schedule"][k] == v for k, v in selected.items())
        results[arm] = verify_card(host, arm, pin, observed, forecast)
        print("checked", arm, flush=True)
    cost = data.receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        dest,
        dict(
            protocol=RULE,
            code=sha(__file__),
            parent=parent,
            counts=sha(COUNTS),
            order=h.hexdigest(),
            seed=seed,
            exposures=counters,
            plan=selected,
            results=results,
            cost=cost,
        ),
    )
    print("terminal", sha(dest), mode, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
