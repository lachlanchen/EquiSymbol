"""One owner for CPU access, optional tasks and a single GPU instance."""

from time import perf_counter
from . import release, answers


class Workspace:
    def __init__(self, ready, enabled=release.ACTIVE):
        self.ready = ready
        self.digest = ready.digest
        self.enabled = enabled
        self.paragraph = None

    # A reader and its explanation panel must travel together.
    # A different reader can reuse this lease and all unrelated tasks.
    paragraph_panel = None

    def paragraph_reader(self, owner):
        from equisymbol.mixed_quotes.studio import Paragraph

        return Paragraph(owner)

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        layout="rows",
        temporary=False,
        ordinal=0,
    ):
        if (
            not isinstance(layout, str)
            or not isinstance(operation, str)
            or not isinstance(temporary, bool)
        ):
            raise ValueError("Choose an available task and layout")
        mixture = layout == "paragraph"
        if not mixture and operation not in ("paths", "recall"):
            if ordinal != 0:
                raise ValueError("Only sampled paths take an ordinal")
            return self.ready.submit(
                page, operation, question, layout=layout, temporary=temporary
            )
        if temporary or (ordinal != 0 and operation != "paths"):
            raise ValueError("Unsupported task settings")
        if mixture:
            if (
                not self.enabled.mixed
                or operation not in ("read", "answer")
                or (operation == "answer") != (question is not None)
            ):
                raise ValueError("Expected an enabled paragraph request")
        elif (
            not self.enabled.accepts(operation)
            or question is not None
            or layout not in ("rows", "columns")
        ):
            raise ValueError("Enter a single question in the main field")
        with self.ready.lock:
            start = perf_counter()
            need = operation != "read"
            elapsed = self.ready.open(need)
            if mixture:
                if (
                    self.paragraph is None
                    or self.paragraph.earlier is not self.ready.app
                ):
                    self.paragraph = self.paragraph_reader(self.ready.app)
                section = self.paragraph
                if not self.ready.large:
                    self.paragraph = None
                out = section.submit(page, operation, question, layout=layout)
            else:
                out = answers.single(
                    self.ready.app.app, page, operation, self.enabled, layout, ordinal
                )
            out.report.update(
                path="writer" if need else "observe",
                writer_loaded=self.ready.large,
                loading_seconds=elapsed,
                total_with_load=perf_counter() - start,
            )
            return out

    def close(self):
        self.paragraph = None
        self.ready.close()
