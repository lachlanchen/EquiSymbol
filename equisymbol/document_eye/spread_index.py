"""Read two specified or retrieved sheets with one visual budget."""

from time import perf_counter
import numpy as np
from . import library, pages, routes, open_pdf, spread

METHODS = ("two", "pair")


def manual(value):
    if not (isinstance(value, (tuple, list)) and len(value) == 2):
        raise ValueError("Supply two page numbers or choose automatic spread search")
    if (
        any(not isinstance(i, int) or isinstance(i, bool) or i < 1 for i in value)
        or value[0] == value[1]
    ):
        raise ValueError("Use two different page numbers starting at one")
    return sorted(value)


def bound_book(shelf, name, choice):
    if not isinstance(name, str) or shelf is None or name not in shelf.volumes:
        raise ValueError("Choose a single installed volume")
    v = shelf.volumes[name]
    ids = manual(choice)
    n = len(v.identities)
    if ids[1] > n:
        raise ValueError("Page out of range")
    images = []
    for i in ids:
        doc = v.page(i - 1)
        if doc.key != v.identities[i - 1] or pages.identity(doc.picture) != doc.key:
            raise ArithmeticError("Page changed during selection")
        images.append(doc.picture)
    preview, boxes = spread.compose(*images)
    return preview, dict(
        book=name,
        number=ids[0],
        numbers=ids,
        count=n,
        pdf=v.directory["source_sha256"],
        rgb=pages.identity(preview),
        sheets=boxes,
        rank=None,
    )


class Directory(open_pdf.OpenPDF):
    """Share the same short-lived visual index with one-sheet queries."""

    def choose_spread(self, reader, data, question, method):
        with self.lock:
            self.expire()
            cache = self.cached
            self.cached = None
            if method not in METHODS:
                raise ValueError("Unknown two-page search")
            at = perf_counter()
            raw = library.source(data)
            if not isinstance(raw, bytes):
                raise ValueError("Supply a PDF to choose two pages")
            digest = pages.sha(raw)
            if cache is not None and cache.digest != digest:
                cache = None
            query = reader.question(question).picture
            with library.pdf(raw) as doc:
                count = len(doc)
                if count < 2:
                    raise ValueError("Choose a document with at least two pages")
                with open_pdf.staging(self.encoder, serial=False) as (model, _):
                    if cache is not None:
                        frames = cache.frames
                        if len(frames.identities) != count:
                            raise ArithmeticError("Page count changed")
                    else:
                        ids = []
                        vectors = []
                        for i in range(count):
                            rgb = library.render(doc, i)
                            ids.append(pages.identity(rgb))
                            z, _ = model.encode(rgb, query=False)
                            vectors.append(z)
                        frames = routes.Frames(tuple(ids), np.stack(vectors))
                    vector, _ = model.encode(query, query=True)
            # Only CPU vectors survive the restoration. Never hold accelerator
            # weights while computing an all-pairs comparison or reading a reply.
            if method == "pair":
                vote = spread.Search(frames).best(vector)
                selected = vote.sheets
                ties = vote.ties
                evidence = vote.record()
            else:
                selected = spread.pair_of_ranks(frames, vector)
                scores = frames.scores(vector)
                ties = int(np.sum(scores == scores[selected[1] - 1]))
                evidence = dict(
                    order=list(selected),
                    scores=[float(scores[i - 1]) for i in selected],
                )
            im, note = spread.from_pdf(raw, selected, frames=frames)
            note["rank"] = dict(
                method="picture_" + method,
                ties=ties,
                reused=cache is not None,
                question=pages.identity(query),
                details=evidence,
                seconds=perf_counter() - at,
            )
            self.cached = open_pdf._Cached(
                digest, frames, open_pdf.monotonic() + self.ttl
            )
            return im, note


def choose(net, shelf, uploaded, question, page, scope):
    if set(scope) - {"spread", "book"}:
        raise ValueError("Choose either one sheet or a spread")
    pair = scope["spread"]
    if "book" in scope:
        if page is not None:
            raise ValueError("Choose a volume or supply one PDF directly")
        return bound_book(shelf, scope["book"], pair)
    if not isinstance(page, bytes) or not page.startswith(b"%PDF-"):
        raise ValueError("Choose two pages of the same PDF")
    if isinstance(pair, str):
        if uploaded is None:
            raise ValueError("Enter two page numbers or start with --search-pdf")
        return uploaded.choose_spread(net.eye, page, question, pair)
    return spread.from_pdf(page, manual(pair))
