"""A foreground lease with an explicit, independently usable CPU path."""

from contextlib import ExitStack
from threading import Lock
from time import perf_counter


def ask(app, page, question, layout):
    from equisymbol.answer_runs.desk import Quotation
    from equisymbol.paired_stream import PairedStrip

    # The existing scene reader verifies both image layers at the selected span.
    out = app.app.base.submit(page, "answer", question, layout=layout, reader="small")
    span = out.report["bounds"]
    if out.report["method"] != "small" or PairedStrip.loads(
        out.reply.eqr
    ) != PairedStrip.loads(out.source.eqr).select(*span):
        raise ValueError("The original location does not match the quotation")
    metadata = out.reply.record
    out.report.update(
        support=metadata["support"],
        support_cut=metadata["support_cut"],
        accepted=metadata["accepted"],
        camera_update=metadata["update"],
        writing={"intervals": [span]},
    )
    return Quotation(out.source, out.question, out.reply, out.report, out.reply)


class Ready:
    def __init__(self, factory, digest, quick=ask):
        self.factory = factory
        self.digest = digest
        self.quick = quick
        self.assets = ExitStack()
        self.app = None
        self.large = False
        self.closed = False
        self.lock = Lock()

    def close(self):
        with self.lock:
            self.closed = True
            self.app = None
            self.assets.close()

    def open(self, large):
        if self.closed:
            raise RuntimeError("Session closed")
        if self.app is not None and (not large or self.large):
            return 0.0
        start = perf_counter()
        # Leave no CPU helper behind. A later quick call can reopen it
        # even if the original, nonblocking GPU acquisition failed.
        self.app = None
        self.large = False
        self.assets.close()
        try:
            self.app = self.assets.enter_context(self.factory(large))
        except ValueError as ex:
            if large and any(
                k in str(ex)
                for k in ("GPU is busy", "GPU memory", "CUDA device", "Select GPU")
            ):
                raise ValueError(
                    "The 4B writer is unavailable. Your inputs are still here. Use Quick quote for printed pages or Read only for glyphs. / 4B 模型暂不可用。输入已保留，可改用快速摘录或仅读取。"
                ) from ex
            raise
        self.large = large
        return perf_counter() - start

    def submit(self, page, operation, question=None, *, layout="rows", temporary=False):
        if (
            not isinstance(layout, str)
            or not isinstance(operation, str)
            or not isinstance(temporary, bool)
        ):
            raise ValueError("Choose a registered operation and print layout")
        cpu = layout.startswith("quick-")
        if cpu:
            layout = layout[6:]
            if (
                operation != "answer"
                or question is None
                or layout not in ("rows", "columns")
                or temporary
            ):
                raise ValueError(
                    "Quick quotation needs a page, a question and ordinary print"
                )
        from equisymbol.studio_ink.desk import MODES, LAYOUTS

        if operation not in MODES or layout not in (*LAYOUTS, "arthan", "artlatin"):
            raise ValueError("Unknown operation or layout")
        if (operation == "answer") != (question is not None):
            raise ValueError("Add a question only for page answers")
        need = not cpu and operation != "read"
        with self.lock:
            start = perf_counter()
            elapsed = self.open(need)
            if cpu:
                result = self.quick(self.app, page, question, layout)
            else:
                result = self.app.submit(
                    page, operation, question, layout=layout, temporary=temporary
                )
            result.report.update(
                path="quick" if cpu else "writer" if need else "observe",
                writer_loaded=self.large,
                loading_seconds=elapsed,
                total_with_load=perf_counter() - start,
            )
            return result
