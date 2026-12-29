"""One pictured question, two streams from the same printed sheet."""

from time import perf_counter

import numpy as np

from . import history, inquiry, pages, runtime


class Illustrated:
    """Use the published picture comparator in one named history volume."""

    def __init__(self, net, plates, books):
        self.net = net
        self.view = inquiry.Inquiry(net.eye, plates, books)
        if self.view.finder.encoder is None or self.view.finder.frames is None:
            raise ValueError("Open the picture directory for the history volumes")

    def __call__(self, question, edition):
        view = self.view
        if not isinstance(edition, str) or edition not in view.names:
            raise ValueError("Select one indexed history volume")
        started = perf_counter()
        columns = view.columns
        info = columns.details[edition]
        photo = pages.photo(history.picture(question))
        # Reuse exactly this picture in both calls. No proposed character or
        # source text passes to either the image encoder or the writer.
        doc = view.eye.question(photo)
        if doc.key != pages.identity(photo):
            raise ArithmeticError("History question changed")
        finder = view.finder
        _, span, _ = finder.range(view.names[edition])
        v, _ = finder.encoder.encode(doc.picture, query=True)
        scores = np.asarray(finder.frames.scores(v, span))
        if scores.shape != (info["count"],) or not np.isfinite(scores).all():
            raise ValueError("Wrong page scores")
        best = int(np.argmax(scores))
        rank = dict(
            method="picture",
            score=float(scores[best]),
            ties=int(np.sum(scores == scores[best])),
            examined=len(scores),
        )
        number = best + 1
        rgb, address, column = inquiry.evidence(columns, edition, number)
        sheet = rgb.convert("L")
        key = pages.identity(sheet)
        expected = columns.catalog.by_id[edition, number]["record"]["raster"]
        if key != expected or pages.identity(rgb) != address["rgb"]:
            raise ArithmeticError("History page differs from the column directory")
        reply = self.net.ask(photo, page=rgb, mode="wide")
        rec = reply.record
        answer = rec["written"]["wide"]
        if not (
            answer["question"] == rec["evidence"]["question"]["rgb"] == doc.key
            and answer["view"] == rec["evidence"]["source"]["rgb"] == address["rgb"]
            and answer["writer"] == "ink"
            and answer["budget"] == 2560
        ):
            raise ArithmeticError("History answer uses a different input")
        files = {
            ("inquiry-" + k[5:] if k.startswith("wide-") else k): blob
            for k, blob in reply.files.items()
        }
        files["original.png"] = history.png(sheet)
        if column is not None:
            if column.record["source"]["raster"] != expected:
                raise ArithmeticError("Drawing and page disagree")
            if files.keys() & column.files.keys():
                raise ArithmeticError("Repeated asset")
            files.update(column.files)
        citation = dict(
            **info,
            number=number,
            book=info["name"],
            rank=rank,
            rgb=key,
            writer_rgb=address["rgb"],
        )
        return runtime.Envelope(
            dict(
                rec,
                mode="inquiry",
                written={"inquiry": answer},
                illustrations=column.record if column else None,
                citation=citation,
                edition=edition,
                seconds=perf_counter() - started,
                sha256={k: pages.sha(blob) for k, blob in files.items()},
            ),
            files,
        )
