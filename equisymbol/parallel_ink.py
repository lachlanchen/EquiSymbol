"""Launch interval scoring before finding image boundaries.

This is the cut-free interface to the unchanged question engine. It is
for the ordinary *nonempty* interval law and for annotated 32-pixel lines.
Adaptive phone photographs keep the model's normal scan. One in-flight
page per instance. No feature or output from one call enters the next.
"""

import torch
from torch.nn import functional as F

from .ink_span import answer, interval
from .ink_span.eye import TEMPERATURE
from .late_cuts import Reader, boxes, coordinates, draw


def enqueue(reader, passage, question, plan=None):
    """Return windows of *device* scores. Do not wait for their values yet."""
    queued = []
    first = len(question) + 2
    for i, j in interval.windows(len(passage), len(question)):
        sequence = torch.cat(
            (
                reader.marker[1:2],
                question,
                reader.marker[2:3],
                passage[i:j],
                reader.marker[2:3],
            )
        )
        n = len(sequence)
        if plan is None:
            roles = torch.arange(n, device=sequence.device) >= first
            logits = reader.reader(sequence[None], roles.long()[None])[1]
        else:
            # The graph retains one output per bucket. Clone its small
            # boundary score array before that bucket can be used again.
            _, values, roles, live, graph, out = next(
                b for b in plan.buckets if b[0] >= n
            )
            values[0, :n].copy_(sequence)
            values[0, n:].zero_()
            roles[0, :first].zero_()
            roles[0, first:].fill_(1)
            live[0, :n].fill_(True)
            live[0, n:].fill_(False)
            graph.replay()
            logits = out.clone()
        queued.append((i, logits[0, first : n - 1]))
    return queued


def finish(queued):
    scored = []
    for i, scores in queued:
        z = scores.cpu().numpy()
        scored.append((i, z[:, 0], z[:, 1]))
    return interval.choose(scored) if scored else None


class Parallel(Reader):
    """Keep both the pupil and contextual stack in the original precision."""

    def __init__(self, net, *, graph=False):
        if type(net) is not answer.Model:
            raise TypeError("Use only the forced-quotation model")
        super().__init__(net, graph=graph)

    def _picture(self, image, raw, hard):
        if hard or not raw.any((1, 2)).all():
            return self.net.read(image, auto=False, hard=hard)
        optical, reader = self.net.optical, self.net.language
        grid, vectors = optical.eye(torch.from_numpy(raw).to(self.device))
        ix = torch.where(grid[..., 0] >= 0)
        n = len(ix[0])
        if n == 0:
            return draw(image, [], [], (0,) * 6, None)
        if n > 8192:
            return self.net.read(image, auto=False, hard=hard)
        locations = self.location[:n]
        locations.copy_(coordinates(grid, ix), non_blocking=True)

        keys, vision = [], []
        for x in vectors[ix].split(512):
            queries = TEMPERATURE * F.normalize(x.float(), dim=-1)
            prob = (queries @ self.basis.T).float().softmax(-1)
            keys.append(prob @ self.basis)
            vision.append(prob @ reader.directions)
        labels = optical.regions(torch.cat(keys)[None])[0]
        # This transfer also completes the earlier, same-stream copy of
        # locations. The cut indices are determined solely by labels.
        cuts, _ = interval.partition(labels.float().cpu().numpy())
        u, v, w, x = cuts[1:5]
        pending = []
        if v > u and 0 < x - w <= 128:
            marks = torch.cat(vision)
            pending = enqueue(reader, marks[u:v], marks[w:x], self.context)
        rect = boxes(raw, locations.numpy())
        return draw(image, rect[u:v], rect[w:x], cuts, finish(pending))
