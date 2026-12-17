"""Predict a difference between two covered answers in the same image.

Ordinal optical addresses are equality keys only. The model receives their
image measurements. Targets are collected after a page-only contextual read.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F
from radial.stream_image_pointer import Page
from radial.stream_visual_encoder import GLYPH, TURN, PAD
from research.reading_transfer import corpus
from research.reading_transfer.sources import WIDTH, CAPACITY

EPS = 1e-4


def area(passage, labels):
    """Every occurrence, including nested and overlapping appearances."""
    cover = bytearray(len(passage))
    for code in labels:
        i, w = divmod(int(code), WIDTH)
        if i < 0 or i + w >= len(passage):
            raise ValueError("A training interval crossed its page")
        run = passage[i : i + w + 1]
        j = passage.find(run)
        while j >= 0:
            cover[j : j + len(run)] = b"\1" * len(run)
            j = passage.find(run, j + 1)
    if not any(cover):
        raise ValueError("Expected at least one answer")
    return np.frombuffer(cover, dtype=np.uint8)


def paired_ink(rows, pairs, keys, addresses):
    index = {}
    board = np.zeros((len(pairs), CAPACITY), "u1")
    counts = np.zeros(2, dtype=np.int64)
    for j, (left, right) in enumerate(pairs):
        code = int(left), int(right)
        if code in index or left == right:
            raise ValueError("A pair repeats")
        index[code] = j
        previous = None
        for h, r in enumerate(rows[[left, right]]):
            a = int(r["start"]) + int(r["q"])
            n = int(r["p"])
            raw = keys[a : a + n].astype("<u2", copy=False).tobytes()
            passage = raw.decode("utf-16-le", "surrogatepass")
            if len(passage) != n or 0 in keys[a : a + n] or h and raw != previous:
                raise ValueError("Paired images are not identical")
            previous = raw
            start = int(r["address"])
            labels = addresses[start : start + int(r["count"])].tolist()
            covered = area(passage, labels)
            independent, _ = corpus.coverage(passage, labels)
            packed = np.packbits(covered, bitorder="little")
            if int.from_bytes(packed.tobytes(), "little") != independent:
                raise ArithmeticError("Coverage implementations disagree")
            board[j, :n] |= covered << h
            counts[h] += int(covered.sum())
        if (board[j] == 3).any():
            raise ValueError("The two hidden answer sets intersect")
    if len({i for key in index for i in key}) != 2 * len(index):
        raise ValueError("A request was matched twice")
    report = dict(
        sha256=sha256(board.tobytes()).hexdigest(),
        pairs=len(index),
        positions=counts.tolist(),
        occupied=int(np.count_nonzero(board)),
    )
    return board, index, report


class Pairs:
    def __init__(self, course):
        root = corpus.ROOT
        board, index, self.report = paired_ink(
            course.rows,
            course.matches,
            np.memmap(root / "keys", "<u2", "r"),
            np.memmap(root / "sites", "<u4", "r"),
        )
        self.cover = torch.from_numpy(board).to(course.device)
        self.addresses = []
        for plan in course.plans:
            visited = []
            for batch in plan:
                rows = batch.rows
                ids = [index[(rows[j], rows[j + 1])] for j in range(0, 2 * batch.pairs, 2)]
                self.addresses.append(ids)
                visited.extend(ids)
            if sorted(visited) != list(range(len(board))):
                raise ValueError("Mismatch between loss and traversal")

    def __getitem__(self, j):
        ids = self.addresses[j]
        if not ids:
            return None
        return self.cover.index_select(0, torch.as_tensor(ids, device=self.cover.device))


def conceal(page, marks):
    """Build the two damaged views. Drop all layout features for both."""
    n = marks.shape[0] * 2
    if n < 2 or n > len(page.source) or marks.ndim != 2:
        raise ValueError("Invalid paired batch")
    keys, sizes = page.source[:n], page.sizes[:n]
    col = torch.arange(keys.shape[1], device=keys.device)[None, :]
    q, p = sizes[:, :1], sizes[:, 1:]
    addr = col - q
    union = marks.ne(0).repeat_interleave(2, 0)
    cover = union.gather(1, addr.clamp(0, marks.shape[1] - 1).long()) & (addr >= 0) & (addr < p)
    damaged = keys.masked_fill(cover, 0)
    return Page(damaged, torch.zeros_like(page.layout[:n]), None, sizes), col < q


def intact(page, n):
    """Strip questions. Give each distinct page just its two turn boundaries."""
    keys = page.source[: 2 * n : 2]
    widths = page.sizes[: 2 * n : 2]
    t = keys.shape[1]
    w = ((t + 1 + 3) // 4) * 4
    col = torch.arange(w, device=keys.device)[None]
    start, length = widths[:, :1], widths[:, 1:]
    real = (col > 0) & (col <= length)
    live = col < length + 2
    ids = keys.gather(1, (col + start - 1).clamp(0, t - 1).long()).masked_fill(~real, 0)
    roles = torch.where(real, GLYPH, torch.where(live, TURN, PAD))
    return ids, roles, live


def collapse(states, mask):
    num = mask.sum(1, keepdim=True)
    torch._assert_async((num > 0).all(), "Empty latent answer or question")
    return (states.float() * mask[..., None]).sum(1) / num


@torch.no_grad()
def differences(encoder, bank, page, marks):
    ids, role, live = intact(page, len(marks))
    values = bank[ids.long()].float().masked_fill((ids == 0)[..., None], 0)
    h = encoder(values, role, attend=live)
    cells = h[:, 1 : 1 + page.source.shape[1]]
    a = marks[:, : cells.shape[1]]
    return collapse(cells, a.eq(1)) - collapse(cells, a.eq(2))


def alignment(prediction, target):
    """Direction of each answer contrast in single precision."""
    a = F.normalize(prediction.float(), dim=-1, eps=EPS)
    b = F.normalize(target.detach().float(), dim=-1, eps=EPS)
    return (a * b).sum(-1)


def predict(net, matrix, bank, page, marks):
    target = differences(net.encoder, bank, page, marks)
    damaged, query = conceal(page, marks)
    hidden = net.states(damaged, bank)
    u = collapse(hidden, query)
    return alignment(F.linear(u[0::2] - u[1::2], matrix), target)
