"""In-place-free interventions on one isolated evaluation reader.

Each depth still receives its normal inputs. The switch controls only
which fields may write to a receiving window's memory. Forward hooks
validate the physical exposure and independently reconstruct the reader's
preprojection view with a dense binary64 reduction.
"""

from contextlib import ExitStack, contextmanager
import numpy as np
import torch
from equisymbol.page_memory import SLOTS, CHANNELS
from equisymbol.scan_intervals import Windows

SWITCHES = ("11", "10", "01", "00")


def physical(sizes, weights):
    """Count a mark's actual appearances, without log coverage or integer quotients."""
    if not len(sizes) or len(weights) != len(sizes):
        raise ValueError("Missing window")
    query = int(sizes[0][0])
    n = (len(sizes) - 1) * Windows(query, 1).step + int(sizes[-1][1])
    plan = list(Windows(query, n))
    if [(query, b - a) for a, b in plan] != [tuple(v) for v in sizes]:
        raise ValueError("Field boundaries changed")
    copies = np.zeros(n, np.int32)
    for a, b in plan:
        copies[a:b] += 1
    total = np.zeros(n, np.float64)
    for (a, b), w in zip(plan, weights, strict=True):
        body = w[query : query + b - a]
        if (
            np.any(w[:query])
            or np.any(w[query + b - a :])
            or not np.allclose(body, 1.0 / copies[a:b], rtol=2e-6, atol=0)
        ):
            raise ValueError("Question weight, padding or overlap error")
        total[a:b] += body
    error = float(np.abs(total - 1).max())
    if not error < 3e-6:
        raise ValueError("Missing mark")
    return dict(
        windows=len(plan), marks=n, repeated=int((copies > 1).sum()), vote_error=error
    )


def independent(k, mass, connected, view):
    """One request at a time. Compare grouped reduction to explicit probabilities."""
    a, b, values = k.double().split((SLOTS, SLOTS, CHANNELS), -1)
    # The unshifted log weight includes the reciprocal coverage. Zero-mass
    # runs may listen. They never write, even with a large key.
    logits = a + mass.double().log().unsqueeze(2)
    if connected:
        logits = logits.flatten(0, 1)[None]
        values = values.flatten(0, 1)[None]
    p = logits.softmax(1)
    error = (p.sum(1) - 1).abs().max()
    z = p.transpose(1, 2) @ values
    out = b.softmax(-1) @ z
    drift = ((out - view.double()).abs() / (1 + out.abs())).max()
    return torch.stack((error, drift))


@contextmanager
def observe(net, switches):
    if (
        switches not in SWITCHES
        or net.training
        or net.arm != "page"
        or len(net.memory) != 2
        or torch.is_grad_enabled()
    ):
        raise ValueError("Use the trained Page reader for a single inference")
    trace = dict(windows=0, marks=0, repeated=0, vote_error=0.0)
    seen = []
    audits = []
    stash = {}

    def witness(_, args):
        if trace["windows"] or len(args) != 1:
            raise ValueError("Multiple pages in one call")
        scan = args[0]
        if scan.count != 1 or scan.requests.any():
            raise ValueError("Expect a single complete page")
        trace.update(physical(scan.field.sizes.tolist(), scan.coverage.cpu().numpy()))

    def intercept(depth):
        connected = switches[depth] == "1"

        def grouping(_, args):
            x, xy, mass, requests, count = args
            if (
                count != 1
                or depth != len(seen)
                or trace["windows"] != len(requests)
                or stash
            ):
                raise ValueError("Unexpected memory order")
            stash["mass"] = mass
            seen.append(depth)
            if not connected:
                return (
                    x,
                    xy,
                    mass,
                    torch.arange(len(requests), device=requests.device),
                    len(requests),
                )

        def keys(_, args, k):
            stash["k"] = k

        def projection(_, args):
            audits.append(
                independent(stash.pop("k"), stash.pop("mass"), connected, args[0])
            )

        return grouping, keys, projection

    with ExitStack() as manager:
        manager.enter_context(net.register_forward_pre_hook(witness))
        for j, module in enumerate(net.memory):
            before, during, after = intercept(j)
            manager.enter_context(module.register_forward_pre_hook(before))
            manager.enter_context(module.keys.register_forward_hook(during))
            manager.enter_context(module.project.register_forward_pre_hook(after))
        yield trace
    if (
        len(seen) != len(audits)
        or stash
        or seen != ([0, 1] if trace["windows"] else [])
    ):
        raise ValueError("Unobserved communication")
    err, delta = torch.stack(audits).amax(0).tolist() if audits else (0.0, 0.0)
    # Relative to 1+|reference|, pixel evidence still has to match exactly.
    if not (err < 2e-11 and delta < 1e-4):
        raise ValueError("Memory path differs from dense reconstruction", err, delta)
    trace.update(slot_error=err, view_error=delta)
