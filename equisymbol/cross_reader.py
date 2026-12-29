"""Answer a pictured question over one or more independent pages.

Each page and question is a packed row of 32×32 ink tiles in source order.
Keep the original media separately. The return values index those media.
"""

from dataclasses import dataclass
import numpy as np
import torch

from . import cross_page as page
from .reading_on import canvas


@dataclass(frozen=True)
class Comparison:
    starts: np.ndarray
    stops: np.ndarray
    scores: np.ndarray
    certainty: np.ndarray
    overlap: np.ndarray
    logits: np.ndarray
    endpoints: tuple = ()

    def _score(self, method):
        if method == "chosen":
            return self.logits[:, 0]
        if method == "raw":
            return self.scores
        if method == "certain":
            return self.certainty
        if method == "overlap":
            return self.overlap
        raise ValueError("Unknown comparison")

    def address(self, method="chosen"):
        score = self._score(method)
        i = int(score.argmax())
        return dict(
            page=i,
            start=int(self.starts[i]),
            end=int(self.stops[i]),
            score=float(score[i]),
        )

    def records(self):
        return [
            dict(
                start=int(a),
                end=int(b),
                raw=float(e),
                certain=float(c),
                overlap=float(h),
                chosen=float(z[0]),
                estimates=z.tolist(),
            )
            for a, b, e, c, h, z in zip(
                self.starts,
                self.stops,
                self.scores,
                self.certainty,
                self.overlap,
                self.logits,
                strict=True,
            )
        ]


def _propose(language, basis, x, n, q, columns, match, exact, archive):
    # In single-page evaluation match Reader.passage exactly: no padding,
    # no attention mask. Batches may have a different last bit.
    positions = torch.arange(x.shape[1], device=x.device)[None]
    segment = (positions >= q[:, None] + 2).long()
    data = torch.nn.functional.embedding(x, basis)
    v = torch.where((x == 0)[..., None], language.marker[2], data)
    v[:, 0] = language.marker[1]
    hidden, ends = language.reader(
        v, segment, None if exact else positions < n[:, None]
    )
    result = page.proposals(hidden, ends, n, q, columns, match)
    if archive:
        ix = q[:, None] + 2 + positions[:, :columns]
        saved = ends.gather(
            1, ix.clamp_max(x.shape[1] - 1)[..., None].expand(-1, -1, 2)
        ).clone()
    else:
        saved = None
    return result, saved


@torch.inference_mode()
def compare(room, judge, passages, question, *, single=False, batch=48, archive=False):
    if not (1 <= batch <= 96 and 1 <= len(passages) <= 512):
        raise ValueError("Use between 1 and 512 nonempty pages")
    if (
        not isinstance(question, bytes)
        or not 0 < len(question) <= 128 * 128
        or len(question) % 128
    ):
        raise ValueError("Use 1 to 128 question glyphs")
    for line in passages:
        if (
            not isinstance(line, bytes)
            or len(line) % 128
            or not 0 < len(line) <= 509 * 128 - len(question)
        ):
            raise ValueError("A page and question take at most 509 glyphs together")
    if single:
        batch = 1
    ids, basis, _ = room.extend((line, question) for line in passages)
    sizes = np.array([len(p) for p, _ in ids])
    ask = page.overlap(ids[0][1])
    hints = np.array([ask(p) for p, _ in ids], np.float64)
    order = np.argsort(sizes, kind="stable")
    inverse = np.argsort(order)
    values = []
    tables = []
    for low in range(0, len(order), batch):
        use = order[low : low + batch]
        x, n, q = canvas.inputs([ids[i] for i in use], room.device)
        if single:
            x = x[:, : len(ids[use[0]][1]) + sizes[use[0]] + 3]
        match = torch.as_tensor(hints[use], dtype=torch.float32, device=room.device)
        result, ends = _propose(
            room.reader.language,
            basis,
            x,
            n,
            q,
            int(sizes[use].max()),
            match,
            single,
            archive,
        )
        pred = judge(result.summary)
        values.append(
            torch.cat(
                [
                    m[:, None].double()
                    for m in (result.start, result.stop, result.score, result.log_p)
                ]
                + [pred.double()],
                1,
            )
        )
        if ends is not None:
            tables.append((use, ends))
    results = torch.cat(values).cpu().numpy()[inverse]
    if not np.isfinite(results).all():
        raise ArithmeticError("The language reader returned a nonfinite judgement")
    tables_out = [None] * len(ids) if archive else []
    for use, e in tables:
        for i, a in zip(use, e.cpu().numpy(), strict=True):
            tables_out[i] = a[: sizes[i]].copy()
    return Comparison(
        results[:, 0].astype(int),
        results[:, 1].astype(int),
        results[:, 2],
        results[:, 3],
        hints,
        results[:, 4:].copy(),
        tuple(tables_out),
    )
