"""Recount the readouts in physical order, including whole-sequence and clustered uncertainty."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np
from safetensors.numpy import load_file

from radial.stream_codec import LIMIT
from research import prepare_stream_expansion as source
from research import score_stream_expansion as release
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha

CARD = source.PUBLIC / "verification.json"
HERE = "research/check_stream_expansion.py"
SEED = 112731
DRAWS = 10000


def distance(a, b):
    """Unit insertion, deletion and substitution. Bit columns, no native distance library."""
    if len(a) > len(b):
        a, b = b, a
    n = len(a)
    if not n:
        return len(b)
    high = 1 << (n - 1)
    masks = {}
    for i, j in enumerate(a):
        masks[j] = masks.get(j, 0) | (1 << i)
    down, up, answer = -1, 0, n
    for j in b:
        x = masks.get(j, 0) | up
        moves = (((x & down) + down) ^ down) | x
        plus = up | ~(moves | down)
        minus = down & moves
        answer += int(bool(plus & high)) - int(bool(minus & high))
        plus = (plus << 1) | 1
        down = (minus << 1) | ~(plus | moves)
        up = plus & moves
    return answer


def exact(correct, keep):
    return dict(total=int(keep.sum()), correct=int(correct[keep].sum()))


def summary(records, truth, guess, seen, has_id):
    assert guess.shape == truth.shape and guess.shape[1] == 4
    assert (guess <= LIMIT).all() and not ((guess[:, :-1] == 0) & (guess[:, 1:] != 0)).any()
    difference = guess != truth
    same = ~np.any(difference, axis=-1)
    g = np.count_nonzero(guess, axis=1)
    t = np.count_nonzero(truth, axis=1)
    right = g == t
    hist = np.histogram2d(t[has_id], g[has_id], bins=(np.arange(6), np.arange(6)))[0]
    tally = Counter()
    per = []
    address = 0
    errors = Counter()
    for count in records["n"].tolist():
        p = slice(address, address + count)
        a = truth[p][truth[p] > 0].tolist()
        b = guess[p][guess[p] > 0].tolist()
        known = has_id[p]
        assert a
        ok = same[p].all()
        visible = seen[p].all()
        yes = a == b
        d = distance(a, b)
        assert (not d) == yes
        tally.update(
            pieces=1,
            reference=len(a),
            hypothesis=len(b),
            empty=int(not b),
            length=int(len(a) == len(b)),
            edit=d,
            whole=int(yes),
            exact_cells=int(ok),
            strict_exact=int(ok and visible),
            visible=int(visible),
            whole_on_visible=int(yes and visible),
        )
        if not yes:
            errors[
                "length"
                if len(a) != len(b)
                else "count_compensation"
                if not np.all(right[p])
                else "identity_only"
            ] += 1
        if yes and not ok:
            errors["different_owners_same_sequence"] += 1
        per.append((int((same[p] & known).sum()), int(known.sum()), int(yes), 1, d, len(a)))
        address += count
    assert address == len(truth)
    metrics = dict(
        primary=exact(same, has_id),
        all_visible_required=exact(same & seen, np.ones(len(t), bool)),
        with_picture=exact(same, seen),
        without_picture=exact(same, ~seen),
        unavailable_id=exact(same, ~has_id),
        slots=exact(~difference, (truth > 0) & has_id[:, None]),
        count=exact(right, has_id),
        identity_when_count_known=exact(same, has_id & right & (t > 0)),
        nonempty=exact(same, (t > 0) & has_id),
        by_count=[exact(same, (t == j) & has_id) for j in range(5)],
        confusion=hist.astype(int).tolist(),
        pieces=dict(tally),
    )
    return metrics, dict(errors), np.asarray(per, dtype=np.int64)


def paired(keys, values):
    modes = list(values)
    assert modes[0] == "ordinary"
    groups, reverse = np.unique(keys, return_inverse=True)
    steps = []
    for mode in modes:
        a = np.zeros((len(groups), 6), np.int64)
        np.add.at(a, reverse, values[mode])
        assert a[:, 1::2].min() > 0
        steps.append(a[:, ::2] / a[:, 1::2])
    table = np.stack(steps, axis=1)
    effect = table[:, 1:] - table[:, :1]
    rng = np.random.Generator(np.random.PCG64(SEED))
    res = np.concatenate(
        [
            effect[rng.integers(len(groups), size=(min(100, DRAWS - i), len(groups)))].mean(1)
            for i in range(0, DRAWS, 100)
        ]
    )
    labels = ["cells", "sequence", "edit_rate"]
    bounds = np.quantile(res, [0.025, 0.975], axis=0)
    return dict(
        seed=SEED,
        unit="family",
        draws=DRAWS,
        clusters=len(groups),
        means={
            name: dict(zip(labels, m.tolist(), strict=True))
            for name, m in zip(modes, table.mean(0), strict=True)
        },
        versus_ordinary={
            name: {
                label: dict(delta=effect[:, i, j].mean().item(), ci=bounds[:, i, j].tolist())
                for j, label in enumerate(labels)
            }
            for i, name in enumerate(modes[1:])
        },
    )


def main(pin):
    start = perf_counter()
    cgroup = cpu()
    if not __debug__ or CARD.exists():
        raise RuntimeError("Need an unchecked run")
    x = release.verify(pin)
    release.fit.verify_schedule()
    dev = source.base.FILES
    blocks = np.load(dev / "dev.npy", allow_pickle=False)
    ids = np.fromfile(dev / "dev.u16", dtype="<u2")
    assert np.array_equal(blocks["offset"], np.cumsum(blocks["n"]) - blocks["n"])
    gold = np.fromfile(source.TABLE / "dev.u16", dtype="<u2").reshape(-1, 4)
    seen = np.fromfile(release.OUTPUT / "visible.bool", dtype=np.bool_)
    present = ids != 65535
    optical = load_file(str(release.fit.base.FEATURES_DIR / "dev.safetensors"))
    assert np.array_equal(seen, np.isin(ids, optical["indices"]))
    detail = {}
    raw = {}
    rates = {}
    for k in release.MODES:
        scores, errors, per = summary(
            blocks,
            gold,
            np.fromfile(release.OUTPUT / (k + ".u16"), dtype="<u2").reshape(-1, 4),
            seen,
            present,
        )
        assert scores == x["metrics"][k], k
        raw[k] = per
        detail[k] = errors
        rates[k] = scores["primary"]["correct"]
    params = x["parameters"]
    near = [k for k in ("projected", "tied") if max(rates.values()) - rates[k] <= present.sum() / 200]
    pick = (
        sorted(near, key=lambda m: (params[m]["total"], -rates[m]))[0]
        if near
        else max(rates, key=rates.get)
    )
    assert x["decision"]["choice"] == pick
    assert x["decision"]["selected"] == bool(
        rates[pick] >= 0.95 * present.sum() and params[pick]["total"] < 1371076 + 34840 * 128
    )
    assert x == release.verify(pin)
    comparison = paired(blocks["family"], raw)
    result = dict(
        scores=pin,
        code=sha(HERE),
        choice=pick,
        piece_diagnosis=detail,
        matched=comparison,
        recount=True,
        cost=receipt(cgroup, start),
    )
    assert not result["cost"]["swap_bytes"]
    write(CARD, result)
    print(sha(CARD), detail, comparison["clusters"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
