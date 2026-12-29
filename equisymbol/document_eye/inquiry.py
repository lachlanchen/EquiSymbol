"""Read a short question as a page query and a request for a printed series.

No access to an answer key, topic transcription, prompt list or gallery of
expected pages. A page in the prose directory must be the same PDF sheet as
the corresponding page in the column index.
"""

from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

import numpy as np

from . import history, routes, pages


def ranks(values):
    """One plus number strictly ahead, including ties for the first place."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected one finite observation per column")
    return (1 + len(x) - np.searchsorted(np.sort(x), x, side="right")).tolist()


def decide(layer, weights, edition, scores, *, trace=False):
    """Certify a mixed top page for every compatible completion of stored tails.

    Use Python integers after reading physical scores. In particular do not
    introduce an epsilon before comparing the two best mixed bounds.
    """
    count = layer.labels
    scale, _, low, high = layer.bounds(weights)
    if count < 2 or scale < 1 or len(low) != len(high) or len(layer.pages) != len(low):
        raise ValueError("Invalid bounds for the printed series")
    scores = np.asarray(scores)
    if scores.ndim != 1:
        raise ValueError("Unrecognized page scores")
    columns = [
        (index, sheet)
        for index, (volume, sheet) in enumerate(layer.pages)
        if volume == edition
    ]
    if not columns or not all(0 < i <= len(scores) for _, i in columns):
        raise ValueError("Missing column scores")
    seq = [j for _, j in columns]
    if seq != sorted(set(seq)):
        raise ValueError("Wrong volume order")
    order = ranks([scores[j - 1] for j in seq])
    bounds = []
    for (i, n), r in zip(columns, order, strict=True):
        a, b = low[i], high[i]
        if not (0 <= a <= b) or not isinstance(a, int) or not isinstance(b, int):
            raise ValueError("Inconsistent integer evidence")
        bounds.append((scale + count * a, scale + count * b, r, n))

    def choose(which, omit=None):
        best = None
        for row in bounds:
            if row[3] == omit:
                continue
            if best is None or row[which] * best[2] > best[which] * row[2]:
                best = row
        return best

    winner = choose(0)
    rival = choose(1, winner[3])
    certified = rival is None or winner[0] * rival[2] > rival[1] * winner[2]

    def explain(row):
        if row is None:
            return None
        lo, hi, rank, page = row
        return dict(
            page=page,
            context_rank=rank,
            lower=float(Fraction(lo, rank * scale)),
            upper=float(Fraction(hi, rank * scale)),
        )

    out = dict(
        edition=edition,
        columns=len(columns),
        context=seq[order.index(1)],
        joint=winner[3] if certified else None,
        lead=explain(winner),
        rival=explain(rival),
    )
    if trace:
        out.update(
            common=str(scale),
            labels=count,
            rows=[(str(a), str(b), r, n) for a, b, r, n in bounds],
        )
    return out


@dataclass
class Reading:
    edition: str
    question: bytes
    report: dict

    def address(self, method):
        if method not in ("heading", "context", "joint", "pictured"):
            raise ValueError("Unknown search")
        return self.report[method]


class Inquiry:
    """Two views of the same question. Optional whole-picture comparator."""

    def __init__(self, eye, columns, books):
        self.eye = eye
        self.columns = columns
        if eye.stamp != books.stamp:
            raise ValueError("Different page reader")
        self.finder = routes.Finder(
            books,
            frames=getattr(books, "frames", None),
            encoder=getattr(books, "encoder", None),
        )
        self.names = {}
        for edition, info in columns.details.items():
            name = info["name"]
            if name not in books.names:
                continue
            book = books.volumes[books.names.index(name)]
            if (
                len(book.identities) != info["count"]
                or book.directory["source_sha256"] != info["original"]
            ):
                raise ValueError("Different editions in visual indices")
            self.names[edition] = name

    def search(self, question, edition, *, pictured=False, trace=False):
        """The optional comparator also sees the complete picture, never text."""
        start = perf_counter()
        if edition not in self.names:
            raise ValueError("Choose one history in both directories")
        name = self.names[edition]
        query = history.picture(question)
        view = self.columns.locate(query, edition)
        chosen = view.selection["answer"]
        mark = perf_counter()
        doc = self.eye.question(query)
        metric, diag = self.finder.optical(
            doc.view.marks, book=name, methods=("bigram",)
        )
        scores = metric["bigram"]
        if len(scores) != self.columns.details[edition]["count"]:
            raise ValueError("Wrong page count in directory")
        raw = perf_counter()
        evidence = decide(
            self.columns.catalog.layers["all"],
            view.request["weights"],
            edition,
            scores,
            trace=trace,
        )
        now = perf_counter()
        report = dict(
            **evidence,
            heading=chosen["page"] if chosen is not None else None,
            proposal=view.request,
            selection=view.selection,
            query=doc.key,
            details=diag,
            clock=dict(heading=mark - start, context=raw - mark, merge=now - raw),
        )
        if trace:
            report["prose"] = scores.tolist()
        if pictured:
            if self.finder.frames is None or self.finder.encoder is None:
                raise ValueError("Comparison needs an image encoder")
            _, span, _ = self.finder.range(name)
            vec, _ = self.finder.encoder.encode(doc.picture, query=True)
            dot = self.finder.frames.scores(vec, span)
            if len(dot) != len(scores) or not np.isfinite(dot).all():
                raise ValueError("Invalid image comparison")
            report["pictured"] = int(np.argmax(dot)) + 1
            report["clock"]["picture_extra"] = perf_counter() - now
            if trace:
                report["dense"] = dot.tolist()
        return Reading(edition, view.question, report)


def evidence(desk, edition, number):
    """Repeat the original detector on a checked sheet and keep its actual cuts.

    A missing column cannot be silently filled from a nearby page. Such a sheet
    can still support a separate question about its text.
    """
    pic, leaf, meta = desk.catalog.originals(
        desk.camera, desk.sources[edition], edition, number
    )
    rgb = pic.convert("RGB")
    address = dict(
        book=desk.details[edition]["name"],
        number=number,
        pdf=desk.details[edition]["original"],
        count=desk.details[edition]["count"],
        rgb=pages.identity(rgb),
    )
    if meta["status"] != "ready":
        return rgb, address, None
    choice = dict(edition=edition, page=number)
    col = history.export(leaf, meta, {}, dict(answer=choice, status="ready"))
    if col.record["source"] != meta:
        raise ArithmeticError("Wrong column")
    return rgb, address, col
