"""Draw and read at the same time on 32-pixel physical strips.

The context network sees the ordered centre embeddings, never a crop.
Any adaptive or two-photo request follows the ordinary reader path.
"""

import threading
import numpy as np
import torch
from .ink_span import camera, interval, answer
from .visible_reply import Carrier
from .visual_dialogue.reading_edition import printed
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon


def boxes(raw, sites):
    """Partition all lines simultaneously, preserving the per-row lexicographic cuts.

    sites is a sorted array of (line, centre, width), one row per detection.
    Exclude detections on empty lines as in camera.geometry. Offsets and
    crossover costs live in separate coordinate systems.
    """
    if not len(sites):
        return []
    rows, height, w = raw.shape
    r, c, width = np.asarray(sites, dtype=np.int64).T
    if (
        r.min() < 0
        or r.max() >= rows
        or c.min() < 0
        or c.max() >= w
        or width.min() < 1
        or width.max() > 64
    ):
        raise ValueError("Out-of-range physical support")
    abspos = r * w + c
    if not np.all(np.diff(abspos) > 0):
        raise ValueError("Centres must follow row order")
    filled = raw.max(1) > 0
    if not filled.any(1)[r].all():
        raise ValueError("Do not pass sites on blank rows")
    first = np.r_[True, r[1:] != r[:-1]]
    last = np.r_[first[1:], True]
    left = c - width // 2
    right = left + width
    start = np.empty_like(c)
    stop = np.empty_like(c)
    start[first] = np.minimum(filled.argmax(1)[r[first]], c[first])
    stop[last] = np.maximum(w - filled[:, ::-1].argmax(1)[r[last]], c[last] + 1)
    # Local x is the first column owned by the cell on the right.
    flat = np.arange(rows * w, dtype=np.int64)
    owner = np.searchsorted(abspos, flat) - 1
    keep = (owner >= 0) & ~last[owner]
    i = owner[keep]
    x = flat[keep] % w
    cross = np.minimum(raw[:, :, 1:], raw[:, :, :-1]).sum(1, dtype=np.int64)
    cost = cross[r[i], x - 1] * (4 * w + 128) + np.abs(x * 2 - right[i] - left[i + 1])
    middle = np.maximum(np.abs(x - c[i]), np.abs(c[i + 1] - x))
    cost = (cost * (w + 1) + middle) * (w + 1) + x
    best = np.full(c.shape, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(best, i, cost)
    start[~first] = stop[~last] = best[~last] % (w + 1)
    # Drop only empty outside columns. Preserve an empty strip if the
    # detector itself assigned an empty site between two strokes.
    dark = np.flatnonzero(filled)
    u = np.searchsorted(dark, start + r * w)
    v = np.searchsorted(dark, stop + r * w)
    live = u < v
    start[live] = dark[u[live]] % w
    stop[live] = dark[v[live] - 1] % w + 1
    return np.stack((start, r * height, stop, (r + 1) * height), axis=1).tolist()


def coordinates(grid, index):
    line, column = index
    z = grid[line, column]
    return torch.stack(
        (line, 4 * column + z[:, 1:5].argmax(1), 1 + z[:, 5:].argmax(1)), 1
    )


def draw(image, passage, question, cuts, bounds):
    if bounds is None:
        flag = (
            "no_passage"
            if not passage
            else "no_question"
            if not question
            else "question_limit"
        )
        return answer.Answer(flag, passage, question, cuts)
    a, b, score = bounds
    assert 0 <= a < b <= len(passage) and b - a <= 128
    ink = Folio(tuple(Glyph.from_image(image.crop(tuple(box))) for box in passage[a:b]))
    packet = Carrier.make(lexicon(), ink)
    pixels, places = printed(packet)
    return answer.Answer(
        "complete",
        passage,
        question,
        cuts,
        bounds[:2],
        score,
        packet.payload,
        pixels,
        places,
    )


class Reader:
    """One stateful executor per process. It holds weights and reusable scratch space."""

    def __init__(self, net, *, graph=False):
        self.net = net
        self.device = net.language.marker.device
        if self.device.type != "cuda" or net.training:
            raise ValueError("Restore an inference reader on a CUDA device")
        self.lock = threading.Lock()
        with torch.inference_mode(), torch.cuda.device(self.device):
            self.basis = net.optical.eye.keys()
            self.location = torch.empty(
                (8192, 3), dtype=torch.int64, device="cpu", pin_memory=True
            )
            self.ready = torch.cuda.Event()
            self.context = Plan(net.language.reader) if graph else None

    @torch.inference_mode()
    def read(self, image, question=None, *, auto=False, hard=False):
        with self.lock, torch.cuda.device(self.device):
            if question is not None or (auto if isinstance(auto, bool) else any(auto)):
                return self.net.read(image, question, auto=auto, hard=hard)
            raw = camera.line_array(camera.gray(image))
            if raw.shape[0] > 32 or raw.shape[0] * raw.shape[-1] > 384000:
                return self.net.read(image, auto=False, hard=hard)
            return self._picture(image, raw, hard)

    def _picture(self, image, raw, hard):
        optical = self.net.optical
        semantic = self.net.language
        lines = torch.from_numpy(raw).to(self.device)
        grid, vectors = optical.eye(lines)
        ix = torch.where(grid[..., 0] >= 0)
        if not len(ix[0]):
            return draw(image, [], [], (0,) * 6, None)
        if len(ix[0]) > 8192 or not raw.any((1, 2)).all():
            # Empty rows have layout-specific exclusions.
            return self.net.read(image, auto=False, hard=hard)
        points = coordinates(grid, ix)
        positions = self.location[: len(ix[0])]
        positions.copy_(points, non_blocking=True)
        self.ready.record()
        states = []
        keypoints = []
        for queries in vectors[ix].split(512):
            prob = optical.eye.read(queries, hard)
            states.append(prob @ semantic.directions)
            keypoints.append(prob @ self.basis)
        z = optical.regions(torch.cat(keypoints)[None])[0]
        self.ready.synchronize()
        rect = boxes(raw, positions.numpy())
        cuts, _ = interval.partition(z.float().cpu().numpy())
        u, v, w, x = cuts[1:5]
        p = rect[u:v]
        q = rect[w:x]
        result = None
        if len(p) and 0 < len(q) <= 128:
            k = torch.cat(states)
            if self.context is None:
                result = semantic.passage(k[u:v], k[w:x])
            else:
                result = self.context.passage(semantic, k[u:v], k[w:x])
        return draw(image, p, q, cuts, result)


class Plan:
    """Fixed launch plans. Only visible keys contribute to each attention sum."""

    def __init__(self, module, lengths=(96, 160, 224, 288, 352, 416, 512)):
        device = next(module.parameters()).device
        stream = torch.cuda.Stream(device=device)
        self.buckets = []
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for length in lengths:
                values = torch.zeros(
                    (1, length, module.pos.weight.shape[-1]), device=device
                )
                roles = torch.zeros((1, length), device=device, dtype=torch.long)
                live = torch.ones((1, length), device=device, dtype=torch.bool)
                for _ in range(3):
                    module(values, roles, live)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    scores = module(values, roles, live)[1]
                self.buckets.append((length, values, roles, live, graph, scores))
        torch.cuda.current_stream().wait_stream(stream)
        self.stream = stream

    def passage(self, reader, p, q):
        scores = []
        first = len(q) + 2
        for i, j in interval.windows(len(p), len(q)):
            n = first + j - i + 1
            _, values, roles, live, graph, output = next(
                b for b in self.buckets if b[0] >= n
            )
            values[0, :n].copy_(
                torch.cat(
                    (
                        reader.marker[1:2],
                        q,
                        reader.marker[2:3],
                        p[i:j],
                        reader.marker[2:3],
                    )
                )
            )
            values[0, n:].zero_()
            roles[0, :first].zero_()
            roles[0, first:].fill_(1)
            live[0, :n].fill_(True)
            live[0, n:].fill_(False)
            graph.replay()
            logits = output[0, first : n - 1].cpu().numpy()
            scores.append((i, logits[:, 0], logits[:, 1]))
        return interval.choose(scores)
