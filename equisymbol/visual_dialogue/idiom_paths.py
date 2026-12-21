"""Score candidate strips by filling the open sites in two directions.

Each field has a consecutive block left open. The register entry for
unknown ink is zero. Padding has a separate address equal to the number
of output classes. No correct readings, words or strings enter a score.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F

POLICIES = (
    "bridge",
    "paths",
    "forward",
    "reverse",
    "filled",
    "open",
    "centred_filled",
    "centred_open",
    "isolated",
    "exchange",
)


def slot_field(x, y):
    if (
        x.ndim != 2
        or y.ndim != 3
        or x.shape[0] != y.shape[0]
        or not y.shape[1]
        or not 1 <= y.shape[2] <= x.shape[1]
    ):
        raise ValueError("Expected complete fields and a bank of equal-sized strips")
    m = (x.shape[1] - y.shape[2]) // 2
    return slice(m, m + y.shape[2])


def measurements(net, states):
    return net.out_norm(F.silu(net.bind(states)))


def contrast(net, h, y):
    # The output softmax cancels in an odds ratio. Only fetch two rows.
    chosen = F.embedding(y, net.output.weight) - net.output.weight[0]
    bias = net.output.bias[y] - net.output.bias[0]
    return ((h.float() * chosen.float()).sum(-1) + bias.float()).double()


def probability(net, h, y):
    return (
        net.output(h)
        .float()
        .log_softmax(-1)
        .gather(-1, y[..., None])
        .squeeze(-1)
        .double()
    )


def window(table, field):
    pad = field == table.shape[0]
    return table[field.masked_fill(pad, 0)], pad


def read(net, table, x, y):
    """One reading per option plus a shared reading of the blank form.

    Return signed contributions at each site in physical order. This
    also keeps the two conditioning extremes for pseudo-likelihood.
    """
    area = slot_field(x, y)
    b, k, n = y.shape
    sheet = x[:, None, :].expand(-1, k + 1, -1).clone()
    sheet[:, 0, area] = 0
    sheet[:, 1:, area] = y
    left, right = net.directions(*window(table, sheet.flatten(0, 1)))

    def view(t):
        z = t[:, area].reshape(b, k + 1, n, -1)
        return z[:, 1:], z[:, :1]

    pre, empty_l = view(left)
    post, empty_r = view(right)
    h = measurements(net, torch.cat((pre, empty_r.expand_as(post)), -1))
    j = measurements(net, torch.cat((empty_l.expand_as(pre), post), -1))
    f = measurements(net, torch.cat((pre, post), -1))
    e = measurements(net, torch.cat((empty_l, empty_r), -1))
    o = net.output(e).float().log_softmax(-1)
    gaps = o.expand(-1, k, -1, -1).gather(-1, y[..., None]).squeeze(-1).double()
    return torch.stack(
        (contrast(net, h, y), contrast(net, j, y), probability(net, f, y), gaps), -2
    )


def traverse(net, table, x, y):
    """Slow check. Materialise each path field, run both towers and use the full head."""
    area = slot_field(x, y)
    b, k, n = y.shape

    def paths(reverse):
        field = x[:, None, :].expand(-1, k, -1).clone()
        field[:, :, area] = 0
        contributions = [None] * n
        for t in range(n):
            i = n - t - 1 if reverse else t
            j = area.start + i
            where = x.new_full((b * k, 1), j)
            logit = net.given(*window(table, field.flatten(0, 1)), where).reshape(
                b, k, -1
            )
            after = logit.gather(-1, y[:, :, i, None]).squeeze(-1)
            contributions[i] = after.double() - logit[:, :, 0].double()
            field[:, :, j] = y[:, :, i]
        return torch.stack(contributions, -1)

    return torch.stack((paths(False), paths(True)), -2)


def policies(terms, isolated):
    """Exchange only within a competition group. Call on one entire group."""
    if (
        terms.ndim != 4
        or terms.shape[2] != 4
        or isolated.shape not in ((1, *terms.shape[1:]), terms.shape)
    ):
        raise ValueError("Missing a comparison or an option")
    left, right, filled, opened = terms.double().sum(-1).unbind(-1)
    plain_l, plain_r, own_f, own_o = (
        isolated.double().expand_as(terms).sum(-1).unbind(-1)
    )
    whole = 0.5 * (left + right)
    alone = 0.5 * (plain_l + plain_r)
    bridge = whole - alone
    return torch.stack(
        (
            bridge,
            whole,
            left - plain_l,
            right - plain_r,
            filled,
            opened,
            filled - own_f,
            opened - own_o,
            alone,
            bridge.roll(-1, 0),
        ),
        -1,
    )
