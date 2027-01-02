"""Reuse one model for both ordinary and extended reading."""

from dataclasses import replace
from time import perf_counter

from equisymbol.answer_runs import desk, decoder
from . import alphabet, model


class Desk(desk.Desk):
    def __init__(self, original):
        super().__init__(original)
        self.larger = None
        self.standard = self.pen
        self.alphabet = None
        if self.pen:
            current = self.pen.tape
            expanded = alphabet.expand(current)
            extension = model.Extension.install(current, expanded, self.pen.net)
            self.larger = decoder.Writer(expanded, extension)
            self.alphabet = alphabet.manifest(current, expanded)

    def extra(self, payload):
        observed = self.larger.tape.observed(payload)
        return sum(k >= len(self.standard.tape.ink.names) for k in observed)

    def ask(self, page, question):
        started = perf_counter()
        with self.lock:
            if not self.larger:
                raise ValueError("Load a writer before asking a question")
            source = self.reader.read(page)
            q = self.reader.read(question)
            counts = dict(page=self.extra(source.eqr), question=self.extra(q.eqr))
            extra = any(counts.values())
            selected = self.larger if extra else self.standard
            self.pen = selected
            after = perf_counter()
            try:
                answer = super().ask(source.eqr, q.eqr)
            finally:
                self.pen = self.standard
        if source.eqr != answer.source.eqr or q.eqr != answer.question.eqr:
            raise ValueError("The observed glyph stream could not be reopened")
        result = replace(answer, source=source, question=q)
        result.report.update(
            seconds=perf_counter() - started,
            reading_seconds=after - started + answer.report["reading_seconds"],
            additional=counts,
            extended=extra,
            actions=selected.tape.abc.count,
            shape_table=self.alphabet["tiles"],
        )
        return result
