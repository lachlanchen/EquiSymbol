"""Single-edit posterior odds on a physical alphabet.

All inference paths use the optical alphabet shared with the trained model.
Position is chosen over the complete source, even for overlapping contexts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import log
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

from radial.stream_folio import Folio
from . import ink, shape_names
from .gap_reader import GapReader, Shape

ARMS = ("meaning", "permutation", "unigram", "markov")


def han(ch):
    return len(ch) == 1 and "\u4e00" <= ch <= "\u9fff"


def forms(glyph):
    a = shape_names.patch(glyph.original(), glyph.width / 2, glyph.height / 2)
    return cv2.resize(a, (20, 20), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=32768)
def stamp(ch, serif):
    return ink.letter(ch, serif).anonymous()


def print_cells(text, serif):
    """One visible cell per position, with no attached character IDs."""
    return Folio(tuple(stamp(ch, serif) for ch in text))


class Palette:
    """The glyph must match the original full-resolution ink as well as its thumbnail."""

    def __init__(self, labels, images):
        self.chars = [""] + list(map(chr, labels[1:]))
        self.n = n = len(labels)
        if (
            images.dtype != np.uint8
            or images.shape != (2, n, 20, 20)
            or len(set(self.chars)) != n
        ):
            raise ValueError("Ambiguous drawing inventory")
        if labels[0] != 0 or np.count_nonzero(images[:, 0]):
            raise ValueError("Open input must carry no coding marks")
        self.images = images
        self.by_view = {}
        self.ids = {ch: i for i, ch in enumerate(self.chars)}
        self.han = np.array(
            [i for i, ch in enumerate(self.chars) if han(ch)], dtype=np.int64
        )
        for a in range(2):
            for i in range(1, n):
                mark = images[a, i].tobytes()
                if self.by_view.setdefault(mark, i) != i:
                    raise ValueError("More than one address for one visual reading")

    @classmethod
    def open(cls, path):
        with np.load(path) as handle:
            return cls(handle["labels"], handle["ink"])

    def read(self, cell, face):
        cell = cell.anonymous()
        i = self.by_view.get(forms(cell).tobytes())
        if not i or cell != stamp(self.chars[i], face):
            return 0
        return i

    def letter(self, key, face):
        if not 0 < key < self.n:
            raise ValueError("Unknown glyph")
        return stamp(self.chars[key], face)

    def line(self, cells, face):
        return [self.read(x, face) for x in cells.cells]


def ranges(n, width):
    if width < 2 or not n:
        raise ValueError("Invalid window")
    if n <= width:
        return [0]
    result = list(range(0, n + 1 - width, width // 2))
    if result[-1] + width < n:
        result.append(n - width)
    return result


def ownership(n, width):
    """Return window and within-window address for one prediction at every site."""
    starts = ranges(n, width)
    rank = np.full(n, -1)
    index = np.full(n, -1)
    m = min(n, width)
    margins = np.minimum(np.arange(m), np.arange(m)[::-1])
    for j, start in enumerate(starts):
        sel = slice(start, start + m)
        better = margins > rank[sel]
        index[sel][better] = j * width + np.nonzero(better)[0]
        rank[sel][better] = margins[better]
    if (index < 0).any():
        raise ValueError("Uncovered position")
    return starts, index


def lay_out(lines, faces, width, pad):
    stock = []
    choice = []
    styles = []
    if not lines or len(lines) != len(faces):
        raise ValueError("Batch length")
    for line, face in zip(lines, faces, strict=True):
        if not line or any(not 0 <= x < pad for x in line):
            raise ValueError("Character address")
        starts, ix = ownership(len(line), width)
        choice.append(ix + len(stock) * width)
        for start in starts:
            part = line[start : start + width]
            stock.append([*part, *([pad] * (width - len(part)))])
            styles.append(int(face))
    return np.asarray(stock), np.asarray(styles), np.concatenate(choice)


def channel(chars, lists):
    """Column j is the probability law of the observation if j is intended."""
    lookup = {x: k for k, x in enumerate(chars) if han(x)}
    keys = np.array(list(lookup.values()))
    if len(lists) != 3 or len(lookup) < 2 or len(lookup) != sum(map(han, chars)):
        raise ValueError(
            "Three confusion lists and distinct possible readings required"
        )
    noise = np.zeros((len(chars), len(chars)), dtype=np.float64)
    for ch, j in lookup.items():
        diffuse = 1
        for table in lists:
            ids = sorted(
                {lookup[y] for y in table.get(ch, []) if y in lookup and y != ch}
            )
            if ids:
                noise[ids, j] += 0.25 / len(ids)
            else:
                diffuse += 1
        noise[keys, j] += diffuse * 0.25 / (len(keys) - 1)
        noise[j, j] = 0.0
    if not np.allclose(noise.sum(0)[keys], 1.0, rtol=1e-11, atol=1e-11):
        raise ArithmeticError("Incomplete observation probability")
    return noise


@dataclass(frozen=True)
class Change:
    site: int
    predicted: int
    log_odds: float

    @property
    def accepts(self):
        return self.log_odds > 0

    def render(self, line, palette, face, force=False):
        if not (force or self.accepts):
            return line
        if not 0 <= self.site < len(line):
            raise ValueError("Edit position")
        cells = list(line.cells)
        substitute = palette.letter(self.predicted, face)
        if substitute == cells[self.site]:
            raise ValueError("No-op replacement")
        cells[self.site] = substitute
        return Folio(tuple(cells))


def decide(log_values, observations, log_channel, lengths):
    # A row maximum is taken before subtracting constants. This avoids a
    # spurious tie when two large logits differ by less than the total cost.
    base = log_values.gather(1, observations[:, None]).squeeze(-1)
    scores = log_values.double() + log_channel[observations]
    best, addr = scores.max(1)
    relative = best - base.double()
    if int(sum(lengths)) != len(relative) or torch.isnan(relative).any():
        raise ValueError("Invalid scores")
    pack = torch.stack((relative, addr.double()), 1).cpu().numpy()
    first = 0
    result = []
    for n in lengths:
        row = pack[first : first + n]
        i = int(np.argmax(row[:, 0]))
        z, k = row[i]
        result.append(Change(i, int(k), float(z - log(n))) if np.isfinite(z) else None)
        first += n
    return result


class Context:
    """Evaluate all complete conditionals or emit only the winning single substitution."""

    def __init__(self, palette, device, shape=Shape()):
        if shape.classes != palette.n:
            raise ValueError("Incompatible alphabet")
        self.shape = shape
        self.device = device
        self.palette = palette
        self.readers = {}
        self.log_channel = None
        self.freq = None
        self.transition = None

    def tensor(self, a):
        return torch.as_tensor(a, device=self.device)

    def errors(self, lists):
        t = channel(self.palette.chars, lists)
        with np.errstate(divide="ignore"):
            np.log(t, out=t)
        self.log_channel = self.tensor(t)

    def counts(self, un, bi):
        if len(un) != self.palette.n or bi.shape != (len(un), len(un)):
            raise ValueError("Counts dimension")
        freq = self.tensor(un).double() + 1
        freq = freq / freq.sum()
        self.freq = freq.log()
        # Interpolate a sparse row toward its prior. Sentinel row gives the
        # marginal, sentinel column gives the constant for an absent next site.
        mat = self.tensor(bi).double()
        mat.add_(freq[None, :], alpha=32.0)
        mat.div_(mat.sum(dim=1, keepdim=True)).log_()
        self.transition = torch.cat((mat, self.freq[None, :]), 0)
        self.reverse = torch.cat(
            (mat.T.contiguous(), torch.zeros_like(self.freq[None, :])), 0
        )

    @torch.no_grad()
    def add(self, tag, weights, substitution):
        if (
            tag not in ARMS[:2]
            or sorted(substitution) != list(range(self.palette.n))
            or substitution[0] != 0
        ):
            raise ValueError("Bad letter assignment")
        net = GapReader(self.shape)
        net.load_state_dict(load_file(Path(weights)))
        net = net.to(self.device).eval()
        table = net.look(self.tensor(self.palette.images[:, substitution]))
        self.readers[tag] = net, table

    def logits(self, tag, rows, style, selection):
        n, w = rows.shape
        if tag in ARMS[:2]:
            net, table = self.readers[tag]
            padding = rows == self.palette.n
            e = table[style[:, None], rows.masked_fill(padding, 0)]
            return net.given(e, padding).flatten(0, 1)[selection]
        if tag == "unigram":
            return self.freq[None, :].expand(len(selection), -1)
        if tag != "markov":
            raise ValueError("Unknown rule")
        edge = rows.new_full((n, 1), self.palette.n)
        prev = torch.cat((edge, rows[:, :-1]), 1).flatten()[selection]
        after = torch.cat((rows[:, 1:], edge), 1).flatten()[selection]
        return self.transition[prev] + self.reverse[after]

    @torch.no_grad()
    def query(self, lines, faces, arms=ARMS):
        rows, style, selection = map(
            self.tensor, lay_out(lines, faces, self.shape.steps, self.palette.n)
        )
        lengths = list(map(len, lines))
        target = rows.flatten()[selection]
        if self.log_channel is None:
            raise ValueError("Unloaded error channel")
        return {
            tag: decide(
                self.logits(tag, rows, style, selection),
                target,
                self.log_channel,
                lengths,
            )
            for tag in arms
        }

    @torch.no_grad()
    def unexpected(self, lines, faces, arms=ARMS):
        rows, style, selection = map(
            self.tensor, lay_out(lines, faces, self.shape.steps, self.palette.n)
        )
        observed = rows.flatten()[selection]
        out = {}
        for tag in arms:
            y = self.logits(tag, rows, style, selection)
            z = y.double().log_softmax(-1).gather(1, observed[:, None]).squeeze(-1)
            values = (-z).cpu().tolist()
            out[tag] = []
            k = 0
            for line in lines:
                out[tag].append(values[k : k + len(line)])
                k += len(line)
        return out
