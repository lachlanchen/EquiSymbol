"""One irreversible feedback step per actual bitmap, with a batched KV cache."""

from dataclasses import dataclass
import torch
from torch.nn.utils.rnn import pad_sequence

from equisymbol.ink_translation import addresses as a
from equisymbol.ink_translation.pen import Sheet


@dataclass
class Page:
    locations: torch.Tensor
    allowed: torch.Tensor
    keys: object
    past: list


def start(net, inputs, letters, ends):
    h, past = net.hidden(inputs, save=True)
    keys = net.source(h, letters)
    state = h[torch.arange(inputs.shape[0], device=h.device), ends - 1]
    allowed = torch.arange(inputs.shape[1], device=h.device)[None, :] < ends[:, None]
    return Page(ends, allowed, keys, past), net.decisions(state[:, None], keys)


def append(net, page, mark):
    allowed = torch.cat((page.allowed, torch.ones_like(mark, dtype=torch.bool)), 1)
    h, past = net.hidden(
        mark,
        positions=page.locations,
        cache=page.past,
        visible=allowed[:, None, None, :],
        save=True,
    )
    return Page(page.locations + 1, allowed, page.keys, past), net.decisions(
        h, page.keys
    )


def prefills(net, lines):
    device = net.output.device

    def tensor(rows):
        return pad_sequence([torch.tensor(xs) for xs in rows], batch_first=True).to(
            device
        )

    input_ids = tensor(v.keys for v in lines)
    slots = tensor(v.addresses for v in lines)
    length = torch.tensor([len(v.keys) for v in lines], device=device)
    return start(net, input_ids, slots, length)


@torch.inference_mode()
def write(net, ink, lines, *, mode="full", replace=None, limit=a.LIMIT, trace=None):
    if mode not in ("full", "generate") or not lines or not 1 <= limit <= a.LIMIT:
        raise ValueError("Use full or generate mode with one or more readings")
    sheet = Sheet(ink, len(lines), replace)
    page, result = prefills(net, lines)
    ids = []
    running = torch.ones_like(page.locations[:, None], dtype=torch.bool)
    for step in range(limit):
        plain, added = result.masses()
        probability = added if mode == "full" else plain
        winner = torch.where(running, 1 + probability.argmax(-1), a.STOP)
        if trace is not None:
            trace(step, page, result, winner, running, plain, added)
        # The observer issues the only usable next-state inputs.
        mark = sheet(winner)
        ids.append(mark)
        if all(sheet.stopped) or step + 1 == limit:
            break
        running = running & mark.ne(a.STOP)
        page, result = append(net, page, mark)
    return list(sheet.replies(torch.cat(ids, 1), limit))
