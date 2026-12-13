"""An action law revealed one physical mark at a time.

An entry has an anonymous pixel path ending with a segmentation event.
Only after that event is it read back through the equal-distance channel.
The law is conditional on one language state and its actual segmentation.
It does not marginalize over alternative tokenizations of previous text.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from PIL import Image

from .stream_folio import Folio, Glyph
from .stream_raster import pack, unpack, NotASheet
from .stream_tape import Joint

# A stop has no printable content, and an action boundary is not a space.
BOUNDARIES = ("word", "picture", "stop", "close")
WORD, PICTURE, STOP, CLOSE = range(4)
START = len(BOUNDARIES)


def _packed(cell):
    if (cell.width, cell.height) != (32, 32):
        return None
    x = cell.pixels()
    if not ((x[:, :, 3] == 255).all() and (x[:, :, 0, None] == x[:, :, 1:3]).all()):
        return None
    try:
        return pack(x[:, :, 0]).tobytes()
    except NotASheet:
        return None


def _key(cell):
    return cell.width, cell.height, cell.rgba


def _loglaw(x):
    """Normalize with the maximum taken out before addition."""
    s = np.asarray(x, dtype=np.float64)
    if s.ndim != 1 or not s.size or not np.isfinite(s.max()):
        raise ValueError("A distribution needs a finite maximum")
    z = s - s.max()
    return z - math.log(np.exp(z).sum())


@dataclass(frozen=True)
class Edge:
    """Exactly one of cell and boundary is present."""

    cell: Glyph | None = None
    boundary: str | None = None

    def __post_init__(self):
        if self.boundary is None:
            if not isinstance(self.cell, Glyph):
                raise ValueError("Missing original pixels")
        elif self.cell is not None or self.boundary not in BOUNDARIES:
            raise ValueError("Not an action boundary")

    def digest(self):
        return self.cell.digest if self.cell is not None else self.boundary


@dataclass(frozen=True)
class Branch:
    label: str
    logp: float
    choices: int
    mass_winner: str
    best_path: str
    mass_logp: float
    edited: bool


@dataclass(frozen=True)
class Impression:
    surface: Folio
    boundary: str
    steps: tuple[Branch, ...]

    @property
    def logp(self):
        return math.fsum(x.logp for x in self.steps)


class Index:
    """Ragged table of anonymous marks. No additional learned weights.

    Code order is used only for resolving an exact maximum tie. Identical
    glyph edges share an index, including literal UTF-8 fragment rails.
    """

    def __init__(self, joint: Joint, stops: tuple[int, ...]):
        if not isinstance(joint, Joint) or len(stops) not in (1, 2) or len(set(stops)) != len(stops):
            raise ValueError("Need one vocabulary and one or two internal stops")
        if any(
            not isinstance(i, int) or isinstance(i, bool) or not joint.static <= i < joint.start
            for i in stops
        ):
            raise ValueError("Reserved stops only")
        self.joint = joint
        self.stops = tuple(sorted(stops))
        self.count = joint.static + len(stops)
        # Use each distinct scalar or surrogate-escaped byte once during
        # construction. Only literal packed ink survives in the index.
        codes = {}
        dictionary = {}
        path = []
        offset = []
        spelling = joint.alphabet.spelling
        for raw in joint.alphabet.words:
            offset.append(len(path))
            for c in raw.decode("utf-8", "surrogateescape"):
                if c not in codes:
                    tile = spelling.cell(c)
                    data = _packed(tile)
                    if (
                        data is None
                        or data in dictionary
                        or spelling.read(tile.rgba) != c.encode("utf-8", "surrogateescape")
                    ):
                        raise ValueError("Non-injective spelling")
                    codes[c] = dictionary[data] = len(dictionary) + START
                path.append(codes[c])
            path.append(WORD)
        for i in range(len(stops)):
            offset.append(len(path))
            path.append(STOP + i)
        if len(path) >= 2**31 or len(dictionary) + START >= 65536:
            raise ValueError("Unsupported index size")
        self.dictionary = dictionary
        self.table = tuple(dictionary)
        self.path = np.array(path, dtype=np.uint16)
        self.offset = np.array(offset, dtype=np.int32)
        self.roots = self.path[self.offset].astype(np.int32)
        self.size = START + len(dictionary)
        self.tile = lru_cache(maxsize=512)(self._tile)
        for a in (self.path, self.offset, self.roots):
            a.setflags(write=False)

    @property
    def payload(self):
        """All native arrays plus packed RGBA-equivalent marks, excluding runtime objects."""
        return self.path.nbytes + self.offset.nbytes + self.roots.nbytes + 256 * len(self.table)

    def _tile(self, event):
        raw = self.table[event - START]
        a = unpack(np.frombuffer(raw, dtype=np.uint8).reshape(32, 8))
        return Glyph.from_image(Image.fromarray(a))

    def book(self, images=Folio(())):
        return Book(self, images)


class Book:
    """Bind anonymous, exact local pictures for a request."""

    def __init__(self, index: Index, images: Folio):
        if not isinstance(images, Folio) or len(images) > index.joint.code.legal - index.joint.start:
            raise ValueError("Too many local pictures")
        local = {_key(g): i for i, g in enumerate(images.cells)}
        if len(local) != len(images):
            raise ValueError("Deduplicate the originals, then pool occurrence scores")
        self.index = index
        self.local = local
        self.images = images.strip_labels()
        self.starts = {
            _key(g): index.dictionary.get(_packed(g), index.size + j) for j, g in enumerate(images.cells)
        }
        self.roots = (
            np.concatenate([index.roots, np.array(list(self.starts.values()), dtype=np.int32)])
            if local
            else index.roots
        )
        self.width = index.size + len(local)

    def edge(self, event: int):
        if event < START:
            return Edge(boundary=BOUNDARIES[event])
        if event < self.index.size:
            return Edge(self.index.tile(event))
        return Edge(self.images.cells[event - self.index.size])

    def event(self, edge: Edge):
        if edge.cell is None:
            return BOUNDARIES.index(edge.boundary)
        k = self.starts.get(_key(edge.cell))
        if k is None:
            k = self.index.dictionary.get(_packed(edge.cell))
        if k is None:
            raise ValueError("Mark is outside this state")
        return k

    def _labels(self, active, depth):
        if depth == 0:
            return self.roots
        base = self.index
        if len(self.images):
            literal = active < base.count
            if not literal.all():
                if depth != 1:
                    raise RuntimeError("Exceeded the end of an original")
                row = np.full(len(active), PICTURE, dtype=np.int32)
                row[literal] = base.path[base.offset[active[literal]] + depth]
                return row
        return base.path[base.offset[active] + depth]

    def law(self, word_scores, gate=None, slot_scores=None, occurrences=None):
        """Build leaf log masses. Slots can include masked occurrences."""
        base = self.index
        raw = np.asarray(word_scores, dtype=np.float64)
        if raw.shape != (base.stops[-1] + 1,) or any(
            not np.isneginf(raw[i]) for i in range(base.joint.static, len(raw)) if i not in base.stops
        ):
            raise ValueError("Illegal role probability or missing vocabulary rows")
        text = _loglaw(np.concatenate([raw[: base.joint.static], raw[list(base.stops)]]))
        if not self.local:
            if any(x is not None for x in (gate, slot_scores, occurrences)):
                raise ValueError("Unexpected image scores")
            return text
        if gate is None or not math.isfinite(gate):
            raise ValueError("Missing image gate")
        which = np.asarray(occurrences)
        z = _loglaw(slot_scores)
        if (
            which.shape != z.shape
            or which.dtype.kind not in "ui"
            or which.min() < 0
            or which.max() >= len(self.local)
        ):
            raise ValueError("Missing occurrence or invalid slot")
        # Sum in log space, including very unlikely marks that can be
        # selected by an explicit intervention.
        pictured = np.full(len(self.local), -math.inf, dtype=np.float64)
        np.logaddexp.at(pictured, which, z)
        return np.concatenate([text - np.logaddexp(0.0, gate), pictured - np.logaddexp(0.0, -gate)])

    def walk(self, law, policy="path", visit=None):
        """Call visit(prefix, choices) before every edge, including the boundary.

        Return None to leave the decision untouched. An Edge made of real
        pixels can condition the continuation at this prefix. An edit cannot be
        a stop or supply an internal role.
        """
        law = np.asarray(law, dtype=np.float64)
        if policy not in ("path", "mass") or law.shape != self.roots.shape or not np.isfinite(law.max()):
            raise ValueError("Invalid surface distribution")
        active = None
        surface = []
        trace = []
        while True:
            depth = len(surface)
            events = self._labels(active, depth)
            scores = law if active is None else law[active]
            if active is not None and len(active) == 1 and visit is None:
                # A singleton subtree is forced all the way to its
                # delimiter, even when its absolute mass is minute.
                leaf = int(active[0])
                while True:
                    event = (
                        int(self.index.path[self.index.offset[leaf] + len(surface)])
                        if leaf < self.index.count
                        else PICTURE
                    )
                    edge = self.edge(event)
                    label = edge.digest()
                    trace.append(Branch(label, 0.0, 1, label, label, 0.0, False))
                    if event < START:
                        return Impression(Folio(tuple(surface)), edge.boundary, tuple(trace))
                    surface.append(edge.cell)
            menu = Menu(self, events, scores)
            proposed = menu.peak if policy == "path" else menu.mode
            change = None if visit is None else visit(Folio(tuple(surface)), menu)
            if change is not None:
                if not isinstance(change, Edge) or change.boundary in BOUNDARIES[STOP:]:
                    raise ValueError("No external stop or role")
                chosen = self.event(change)
            else:
                chosen = proposed
            here = menu.logmass(chosen)
            if not math.isfinite(here):
                raise ValueError("No such continuation at this prefix")
            edge = self.edge(chosen)
            label = edge.digest()
            trace.append(
                Branch(
                    label,
                    here,
                    menu.fanout,
                    label if menu.mode == chosen else self.edge(menu.mode).digest(),
                    label if menu.peak == chosen else self.edge(menu.peak).digest(),
                    menu.logmass(menu.mode),
                    change is not None,
                )
            )
            if chosen < START:
                return Impression(Folio(tuple(surface)), edge.boundary, tuple(trace))
            surface.append(edge.cell)
            take = events == chosen
            active = np.flatnonzero(take) if active is None else active[take]

    def receive(self, impression: Impression):
        """Resolve the non-textual output before one equal-distance round trip."""
        base, visible, kind = self.index, impression.surface, impression.boundary
        if kind == "word":
            address = base.joint.alphabet.address(visible)
        elif kind == "picture" and len(visible) == 1 and _key(visible.cells[0]) in self.local:
            address = base.joint.start + self.local[_key(visible.cells[0])]
        elif not visible and kind in BOUNDARIES[STOP : STOP + len(base.stops)]:
            address = base.stops[BOUNDARIES.index(kind) - STOP]
        else:
            raise ValueError("Unknown physical action")
        result, _ = base.joint.code.pass_through([address])
        if result != (address,):
            raise ArithmeticError("Changed address in balanced channel")
        return address

    def render(self, sequence):
        """Join adjacent byte pieces without crossing a photograph."""
        spelling = self.index.joint.alphabet.spelling
        cells = []
        block = []
        for r in sequence:
            if r.boundary == "word":
                block.extend(r.surface.cells)
                continue
            if block:
                cells.extend(spelling.render(spelling.bytes(Folio(tuple(block)))).cells)
                block = []
            if r.boundary == "picture":
                cells.extend(r.surface.cells)
        if block:
            cells.extend(spelling.render(spelling.bytes(Folio(tuple(block)))).cells)
        return Folio(tuple(cells))


class Menu:
    """An ephemeral distribution over the next mark of a single action."""

    def __init__(self, book, events, scores):
        self._book = book
        self._events = events
        self._scores = scores
        self._max = float(scores.max())
        # No first-token argmax here. Both group statistics are computed
        # before the first mark is committed. logmass handles tiny edges.
        shifted = np.exp(scores - self._max)
        self._weights = np.bincount(events, weights=shifted)
        self._sum = float(self._weights.sum())
        self.mode = int(self._weights.argmax())
        peak = np.full(len(self._weights), -math.inf)
        np.maximum.at(peak, events, scores)
        self.fanout = int(np.isfinite(peak).sum())
        ties = np.flatnonzero(peak == self._max)
        self.peak = int(ties[0] if len(ties) == 1 else events[(scores == self._max).argmax()])

    def logmass(self, event):
        if event < 0 or event >= len(self._weights):
            return -math.inf
        v = float(self._weights[event])
        if v >= 1e-280:
            return math.log(v) - math.log(self._sum)
        part = self._scores[self._events == event]
        if not len(part) or not np.isfinite(part.max()):
            return -math.inf
        top = part.max()
        return float(top - self._max + math.log(np.exp(part - top).sum()) - math.log(self._sum))

    def probability(self, edge):
        return self.logmass(self._book.event(edge))

    def top(self, k=5):
        """Each result is a physical edge and its conditional log probability."""
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("Need at least one branch")
        codes = np.flatnonzero(np.bincount(self._events[np.isfinite(self._scores)]))
        rank = codes[np.argsort(-self._weights[codes], kind="stable")[:k]]
        if len(rank) and self._weights[rank[-1]] < 1e-280:
            rank = sorted(codes, key=lambda c: -self.logmass(c))[:k]
        return [(self._book.edge(int(c)), self.logmass(c)) for c in rank]
