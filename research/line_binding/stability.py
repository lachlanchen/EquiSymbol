"""A sufficient condition for the leader to survive the insertion of more cells."""

from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np
import torch

from radial import stream_deictic as pointer
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from . import measure, recount
from .questions import PUBLIC, PRIVATE

NOTE = "5e99220d4d515ec0d1c9aef44ece52b0aabb59b6fc58575d4249be0ef1955e39"
RESULT = PUBLIC / "stability.json"
LOG = PRIVATE / "stability.jsonl.gz"
TOL = 1e-10


def alignment(x, y):
    """Maximum retained ink, then earliest ordered injection, with no decoder input."""
    n, m = len(x), len(y)
    if m == 0:
        return "empty", None
    if m > pointer.LIMIT:
        return "outside", None
    if m < n:
        return "short", None
    if not n:
        raise ValueError("Nonempty original required")
    if n == m:
        return ("same" if x == y else "replace"), list(range(n))
    # Dynamic program in the number of extra cells already consumed.
    cost = np.zeros((n + 1, m - n + 1), dtype=np.int32)
    take = np.zeros_like(cost, dtype=np.bool_)
    for i in range(n - 1, -1, -1):
        for extra in range(m - n, -1, -1):
            val = cost[i + 1, extra] + int(x[i] == y[i + extra])
            prefer = extra == m - n or val >= cost[i, extra + 1]
            take[i, extra] = prefer
            cost[i, extra] = val if prefer else cost[i, extra + 1]
    extra = 0
    selected = []
    for i in range(n):
        while not take[i, extra]:
            extra += 1
        selected.append(i + extra)
    assert cost[0, 0] == sum(x[i] == y[v] for i, v in enumerate(selected))
    return "long", selected


def endpoints(index):
    n = len(index)
    if not all(a < b for a, b in zip(index, index[1:])):
        raise ValueError("Endpoint lift must be injective and increasing")
    for a, i in enumerate(index):
        if index[min(a + pointer.WIDTH - 1, n - 1)] - i >= pointer.WIDTH:
            return None
    i, j = np.triu_indices(n)
    mask = j - i < pointer.WIDTH
    return i[mask], j[mask]


def binding(x, y):
    category, index = alignment(x, y)
    if index is None:
        return category, None
    edges = endpoints(index)
    if edges is None:
        return "too_wide", None
    a = np.array(index)
    i, j = edges
    return category, (i, j, a[i], a[j])


def logs(scores):
    z = scores[np.isfinite(scores)].astype(np.float64) / 2
    normal = np.logaddexp.reduce(z)
    return scores.astype(np.float64) / 2 - normal


def compare(old, new, indices, correct, pixels):
    i, j, a, b = indices
    t = logs(old)[i, j]
    whole = logs(new)
    s = whole[a, b]
    assert np.isfinite(t).all() and np.isfinite(s).all()
    p = np.exp(t)
    assert abs(p.sum() - 1) < TOL
    retained = np.logaddexp.reduce(s)
    divergence = float(p @ (t - s))
    conditional = float(p @ (t - (s - retained)))
    leak = float(-np.expm1(retained))
    with np.errstate(under="ignore"):
        root = float(np.sum((np.sqrt(p) - np.exp(s / 2)) ** 2))
    err = abs(divergence - conditional + retained)
    independent = whole.copy()
    independent[a, b] = -np.inf
    err_mass = abs(float(np.exp(independent).sum()) - leak)
    floor = root + leak
    assert err < TOL and err_mass < TOL and conditional >= -TOL and divergence + TOL >= floor
    top = int(np.argmax(t))
    v = np.sort(p)
    gap = (np.sqrt(p[top]) - np.sqrt(v[-2] if len(v) > 1 else 0.0)) ** 2
    certified = bool(gap > 2 * divergence + TOL)
    old_winner = (int(i[top]), int(j[top]) + 1)
    expected = (int(a[top]), int(b[top]) + 1)
    actual = winner(new)
    strict = np.count_nonzero(whole == whole.max()) == 1
    first = int(np.argmax(s))
    agrees = actual == expected
    new_max = independent.max()
    added = bool(new_max == whole.max() and strict)
    conditional_agrees = first == top
    yes_source = old_winner in correct
    yes_pixels = actual in pixels
    # Full winner is strict whenever the theorem's premise holds.
    if certified and not (agrees and strict):
        raise ArithmeticError("Inconsistent numerical certificate")
    return dict(
        n=1,
        divergence=divergence,
        conditional=conditional,
        leak=leak,
        root_cost=root,
        root_margin=float(gap),
        error=err,
        mass_error=err_mass,
        conditional_match=int(conditional_agrees),
        via_new=int(added),
        ties=int(not strict),
        lost_new=int(added and conditional_agrees),
        agrees=int(agrees),
        certificate=int(certified),
        teacher=int(yes_source),
        ink=int(yes_pixels),
        safe_teacher=int(certified and yes_source),
        safe_ink=int(certified and yes_pixels),
        both=int(certified and yes_source and yes_pixels),
        lifted_true=int(agrees and yes_source),
        lost_ink=int(agrees and yes_source and not yes_pixels),
        certified_wrong_ink=int(certified and yes_source and not yes_pixels),
    )


def winner(scores):
    i, j = divmod(int(np.argmax(scores)), len(scores))
    return (i, j + 1)


@torch.inference_mode()
def actual(model, tensor, answer):
    n = tensor.shape[1]
    lengths = torch.tensor([n], dtype=torch.long)
    scores = model.net(tensor, lengths, lengths)[0].numpy()
    assert winner(scores) == (answer["begin"], answer["end"])
    assert scores.shape == (n, n) and not np.isnan(scores).any()
    return scores


def features(foil):
    return torch.from_numpy(np.stack([pointer.picture(g) for g in foil.cells]))[None]


def matches(foil, aim):
    g = [x.digest for x in foil.cells]
    a = [x.digest for x in aim.cells]
    return {(i, i + len(a)) for i in range(len(g) - len(a) + 1) if g[i : i + len(a)] == a}


def observations(pin, cpu_summary, summary):
    templates = recount.originals()
    records = {recount.rowkey(v): v for v in measure.rows(pin)}
    answers = {recount.rowkey(v): v["results"] for v in load_rows(recount.ARCHIVE, cpu_summary["rows"])}
    assert len(answers) == len(records) == 1920
    models = measure.load(read(measure.FRESH)["bindings"])
    teachers = {}
    for key, foil, source in recount.views(templates, records):
        rank, method, face = key
        group, clean, aim = templates[rank]
        assert source == records[key]["source"]
        if method == "typed":
            teachers[rank] = actual(models["parent"], features(clean), answers[key]["parent"]["reply"])
            continue
        category, indices = binding([g.digest for g in clean.cells], [g.digest for g in foil.cells])
        summary[method][category] += 1
        scores = {}
        if indices is not None:
            gold = matches(clean, aim)
            offers = matches(foil, aim)
            assert gold
            u = features(foil)
            for arm in measure.ALL:
                reply = answers[key][arm]["reply"]
                net = actual(models[arm], u, reply)
                scores[arm] = compare(teachers[rank], net, indices, gold, offers)
        yield dict(
            rank=rank,
            method=method,
            face=face,
            source=source,
            group=group,
            category=category,
            scores=scores,
        )


def reduce_rows(rows):
    sums = defaultdict(lambda: defaultdict(Counter))
    residuals = Counter()
    n = 0
    for row in rows:
        n += 1
        for arm, s in row["scores"].items():
            for field in ["error", "mass_error"]:
                residuals[field] = max(residuals[field], s[field])
            for k in (row["category"], "all", row["group"]):
                sums[row["method"] + "/" + k][arm].update(s)
    assert n == 1536
    return dict(
        residuals=dict(residuals), sums={k: {m: dict(v) for m, v in z.items()} for k, z in sums.items()}
    )


def main(pin, replayed):
    start = perf_counter()
    root = cpu()
    if (
        not __debug__
        or sha(recount.RESULT) != replayed
        or sha(PUBLIC / "stability.md") != NOTE
        or RESULT.exists()
        or LOG.exists()
    ):
        raise ValueError("Preserve original stability evaluation")
    cpu_summary = read(recount.RESULT)
    assert cpu_summary["freeze"] == pin and cpu_summary["code"] == sha(recount.__file__)
    summary = defaultdict(Counter)
    digest = save_rows(LOG, observations(pin, cpu_summary, summary))
    result = reduce_rows(load_rows(LOG, digest))
    assert set(summary) == set(measure.STYLES) and all(sum(g.values()) == 768 for g in summary.values())
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        RESULT,
        dict(
            freeze=pin,
            cpu=replayed,
            plan=NOTE,
            code=sha(__file__),
            cases=digest,
            scope=summary,
            resource=cost,
            **result,
        ),
    )
    print("terminal", sha(RESULT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
