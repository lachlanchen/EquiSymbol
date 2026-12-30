"""Private, short-lived article index. The room serializes model requests."""

from secrets import compare_digest, token_hex
from time import monotonic
from . import desk

LIFETIME = 300


class Station:
    def __init__(self, engine, writer=None):
        self.engine = engine
        self.writer = writer
        self.clear()

    @classmethod
    def open(cls, workspace, *, allow_writer=False):
        from .. import paper_search

        study = workspace.study
        shared = (
            study.reader if study is not None and study.language == "cited" else None
        )
        engine = paper_search.Engine.load(
            shared=shared,
            device="cuda:0" if workspace.net.writer is not None else "cpu",
        )
        writer = None
        if allow_writer and workspace.net.writer is not None:
            from .excerpts import Writer

            writer = Writer(workspace.net)
        return cls(engine, writer)

    def features(self):
        from .. import paper_reader as p, paper_search, long_paper

        return dict(
            seconds=LIFETIME,
            pages=long_paper.PAGES,
            marks=long_paper.MARKS,
            writer=self.writer is not None,
            reader=p.ROOT,
            camera=paper_search.LINE,
            index=p.MATCH,
        )

    def clear(self):
        self.volume = None
        self.ticket = None
        self.until = 0.0

    def expire(self):
        if self.until and monotonic() >= self.until:
            self.clear()

    def request(self, obj, book=None):
        if (
            not isinstance(obj, dict)
            or obj.get("room") != "papers"
            or set(obj)
            - {
                "room",
                "question",
                "page",
                "first",
                "last",
                "continuation",
                "rank",
                "compose",
                "answer",
            }
        ):
            raise ValueError("Unexpected article request")
        self.expire()
        question = desk.part(obj["question"])
        use_writer = obj.get("compose", False)
        rank = obj.get("rank", 1)
        answer = obj.get("answer", True)
        if (
            not isinstance(use_writer, bool)
            or not isinstance(answer, bool)
            or (use_writer and (self.writer is None or rank != 1))
            or not isinstance(rank, int)
            or isinstance(rank, bool)
            or not 1 <= rank <= 5
            or (rank != 1 and not answer)
        ):
            raise ValueError("Unavailable answer selection")
        reuse = "continuation" in obj
        if reuse:
            if book is not None or {"page", "first", "last"} & set(obj):
                raise ValueError("An existing article cannot change")
            ticket = obj["continuation"]
            if (
                not self.ticket
                or not isinstance(ticket, str)
                or not ticket.isascii()
                or not compare_digest(self.ticket, ticket)
            ):
                return dict(error="expired")
        elif (book is None) == ("page" not in obj):
            raise ValueError("Supply one PDF, image, text or glyph stream")
        start = monotonic()
        if not reuse:
            self.clear()
            raw = book if book is not None else desk.part(obj["page"])
            self.volume = self.engine.open(
                raw, first=obj.get("first", 1), last=obj.get("last")
            )
        opened = monotonic()
        try:
            packet = self.volume.ask(
                question,
                answer=answer,
                rank=rank,
                writer=self.writer if use_writer else None,
            )
            if sum(map(len, packet.files.values())) > 120 << 20:
                raise ValueError("Take a smaller section")
            response = desk.encode(packet)
        except Exception:
            if not reuse:
                self.clear()
            raise
        self.ticket = token_hex(32)
        self.until = monotonic() + LIFETIME
        return response | dict(
            continuation=self.ticket,
            reused=reuse,
            seconds=LIFETIME,
            processing=dict(open_s=opened - start, query_s=monotonic() - opened),
        )
