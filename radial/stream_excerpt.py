"""Use a learned visual reader on a supplied page or an autonomously located entry."""

from __future__ import annotations
from dataclasses import dataclass
import json
from .stream_folio import Folio
from .stream_indication import consult, restore as titles
from .stream_quotation import Reader, Quotation
from .stream_illustrated_writer import HERE, file_hash

STUDY = "stream-v1/quotation"


def restore(pin, spelling, *, mode=None, root=HERE, device="cpu"):
    def verify(f, token):
        if not token or file_hash(f) != token:
            raise ValueError("Changed selection")
        return json.loads(f.read_bytes())

    loc = root / "evidence" / STUDY
    result = verify(loc / "choice.json", pin)
    name = mode if mode is not None else result["selected"]
    record = verify(loc / (name + ".json"), result["runs"][name])
    if (
        record["binding"] != result["binding"]
        or record["mode"] != name
        or record["loss"] != result["loss"][name]
    ):
        raise ValueError("Wrong reader or criterion")
    address = root / ".local" / STUDY / name / ("epoch" + str(record["selected"]) + ".safetensors")
    return Reader.load(address, record["weight"], spelling.cell("\n"), name, device)


@dataclass(frozen=True)
class Citation:
    selection: Quotation | None
    page: Folio | None
    location: object | None
    text: str | None
    carrier: dict

    @property
    def visual(self):
        return self.selection.chosen if self.selection else Folio(())

    def trace(self):
        query = self.location
        return dict(
            span=self.selection.summary() if self.selection else None,
            found=self.page is not None,
            title=query.literal if query else None,
            title_trace=query.title.trace() if query else None,
            sections=query.page.citations() if query and query.page else [],
            page=self.page.fingerprint if self.page else None,
            received=self.text,
            transport=self.carrier,
        )


class Book:
    """Answer through endpoints. No text inferred from an unrecognized image."""

    def __init__(self, agent, locator, reader):
        self.agent = agent
        self.locator = locator
        self.reader = reader

    @classmethod
    def load(cls, agent, spot_pin, reader_pin, device="cpu"):
        return cls(
            agent,
            titles(spot_pin, device=device),
            restore(reader_pin, agent.joint.alphabet.spelling, device=device),
        )

    def quote(self, question, page, location=None):
        a = self.agent
        chosen = self.reader.quote(question, page) if page is not None else None
        material = chosen.chosen if chosen else Folio(())
        returned, receipt = a.joint.transfer(material)
        # Reading is optional. Preserve every chosen physical cell.
        names = [a.joint.known(c) for c in returned.cells.cells]
        text = "".join(names) if names and all(c is not None for c in names) else None
        return Citation(chosen, page, location, text, receipt)

    def answer(self, q):
        if q.history:
            raise ValueError("Quote from a single page and question")
        with self.agent.guard:
            q.query.verify()
            if q.question is not None:
                q.seen.verify()
                return self.quote(q.query.folio, q.seen.folio)
            result = consult(self.agent, self.locator, q)
            doc = result.page
            page = self.agent.joint.alphabet.spelling.render(doc.text().encode()) if doc else None
            return self.quote(q.query.folio, page, result)
