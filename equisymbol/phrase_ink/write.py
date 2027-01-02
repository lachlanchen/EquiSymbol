"""Write a bounded strip, taking either the strongest run or its strongest prefix."""

import numpy as np
import torch
from .alphabet import MAX_MARKS


class Branches:
    def __init__(self, paths):
        if not paths or paths[0] or len(set(paths)) != len(paths):
            raise ValueError("Expected unique runs with end first")
        self.paths = paths
        self.lengths = np.fromiter(map(len, paths), dtype=np.int16)
        self.maximum = int(self.lengths.max())
        self.first = np.asarray([v[0] if v else 0 for v in paths], dtype=np.intp)
        order = np.argsort(self.first, kind="stable")
        keys, starts = np.unique(self.first[order], return_index=True)
        self.members = dict(
            zip(map(int, keys), np.split(order, starts[1:]), strict=True)
        )

    def grouped(self, weights):
        # A branch numbered 0 may end the whole reply at the root,
        # or simply finish the current run at later positions.
        child = int(np.bincount(self.first, weights).argmax())
        live = self.members[child]
        j = 1
        while len(live) > 1:
            nexts = np.fromiter(
                (self.paths[k][j] if len(self.paths[k]) > j else 0 for k in live),
                dtype=np.intp,
                count=len(live),
            )
            child = int(np.bincount(nexts, weights[live]).argmax())
            live = live[nexts == child]
            j += 1
        return int(live[0])

    def decide(self, logits, room, mode):
        if room < 1 or mode not in ("mark", "run") or len(logits) != len(self.paths):
            raise ValueError("Bad action or remaining width")
        weights = np.array(logits, dtype=np.float64, copy=True)
        if room < self.maximum:
            weights[self.lengths > room] = -np.inf
        i = int(weights.argmax())
        weights -= weights[i]
        np.exp(weights, out=weights)
        total = float(weights.sum())
        if not 1 <= total < np.inf:
            raise FloatingPointError("Invalid run mass")
        # A strict majority is also a strict majority on every ancestor.
        # Roundoff guard only affects whether to do the full traversal.
        j = i if mode == "run" or total < 2 - 1e-8 else self.grouped(weights)
        return (j, i, float(weights[j] / total), 1 / total)


def begin(model, lines):
    device = model.output.device
    size = max(map(len, lines))
    if not min(map(len, lines)) or size + MAX_MARKS > model.shape.max_steps:
        raise ValueError("Source outside context")
    padded = torch.tensor(
        [tuple(t) + (0,) * (size - len(t)) for t in lines], device=device
    )
    ends = torch.tensor(list(map(len, lines)), device=device)
    valid = torch.arange(size, device=device)[None] < ends[:, None]
    h, cache = model.hidden(padded, save=True)
    last = h[torch.arange(len(lines), device=device), ends - 1]
    return model.head(last), (ends, valid, cache)


def after(model, state, seen):
    pos, valid, cache = state
    values = torch.as_tensor(seen, device=pos.device, dtype=torch.long).view(-1, 1)
    valid = torch.cat((valid, torch.ones_like(values, dtype=torch.bool)), dim=1)
    h, cache = model.hidden(
        values, positions=pos, cache=cache, visible=valid[:, None, None, :], save=True
    )
    return model.head(h[:, 0]), (pos + 1, valid, cache)


def output(surface, abc, marks, trace, mode):
    packet = surface.packet(marks)
    widths = [len(abc.paths[x[0]]) for x in trace if x[0]]
    stop = "eos" if not trace[-1][0] else "limit"
    seen = abc.recover(surface, packet, widths)
    if seen != [x[0] for x in trace if x[0]] or (
        stop == "limit" and len(marks) != MAX_MARKS
    ):
        raise ValueError("Output does not replay through its own pictures")
    if packet:
        text = surface.display(packet)
    else:
        text = ""
    return dict(
        packet=packet,
        text=text,
        actions=marks,
        trace=trace,
        widths=widths,
        stop=stop,
        mode=mode,
    )


@torch.inference_mode()
def write(model, abc, branches, surface, lines, mode, *, override=None, observe=None):
    if not lines or branches.paths is not abc.paths:
        raise ValueError("Use the compiled alphabet for the source and destination")
    logits, state = begin(model, lines)
    done = [False] * len(lines)
    traces = [[] for _ in lines]
    marks = [[] for _ in lines]
    for step in range(MAX_MARKS):
        scores = logits.float().cpu().numpy()
        feed = [0] * len(lines)
        for i, row in enumerate(scores):
            if done[i]:
                continue
            room = MAX_MARKS - len(marks[i])
            proposed, top, p, peak = branches.decide(row, room, mode)
            if observe is not None:
                observe(i, step, room, row, (proposed, top, p, peak))
            if override is not None:
                # A user may re-enter a complete run, never a hidden model ID.
                image = override(i, step, proposed)
                if image is not None:
                    path = tuple(surface.reopen(image))
                    if not path or len(path) > room or path not in abc.indices:
                        raise ValueError("Expected one legal replacement")
                    actual = abc.indices[path]
                else:
                    actual = proposed
            else:
                actual = proposed
            traces[i].append((actual, top, p, peak, proposed))
            if actual:
                feedback, cell = abc.feedback(surface, actual)
                marks[i].extend(cell)
                feed[i] = feedback
            done[i] = not actual or len(marks[i]) == MAX_MARKS
        if all(done):
            break
        logits, state = after(model, state, feed)
    return [
        output(surface, abc, field, trace, mode)
        for field, trace in zip(marks, traces, strict=True)
    ]
