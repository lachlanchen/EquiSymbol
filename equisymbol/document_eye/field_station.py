"""Search a local English print directory and return only observed ink.

Inference needs the page rasters, distributions and fitted weights. The small
public records provide integrity checks. No inventory of words, labels or
questions participates in inference.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
from time import monotonic
from . import books, field_directory as d, library, pages

ROOT = library.ROOT
RELEASE = ROOT / "evidence/stream-v1/printed-fields"
PRIVATE = ROOT / ".local/stream-v1/printed-fields"
WEIGHTS = ROOT / "models/glyph-stream/printed-fields/reader.safetensors"
BOOKS = ("ayto", "jin-root", "jin-affix")


def records(pin):
    def get(stage, expected):
        p = RELEASE / (stage + ".json")
        if (
            not expected
            or p.is_symlink()
            or not p.is_file()
            or p.stat().st_size > 4 << 20
        ):
            raise ValueError("Missing printed reader release")
        blob = p.read_bytes()
        if pages.sha(blob) != expected:
            raise ValueError("Changed print release")
        state = json.loads(blob)
        if state.get("stage") != stage:
            raise ValueError("Unexpected print release")
        return state

    ready = get("check", pin)
    scored = get("result", ready["result"])
    if (
        ready["checked"] is not True
        or ready["decision"] != scored["decision"]
        or ready["seal"] != scored["seal"]
    ):
        raise ValueError("Unverified print results")
    sealed = get("seal", scored["seal"])
    index = get("directory", sealed["directory"])
    fit = get("fit", index["fit"])
    if (
        index["sources"] != sealed["sources"]
        or index["sources"] != scored["sources"]
        or fit["sources"] != index["sources"]
        or fit["state"] != index["state"]
        or fit["path"] != str(WEIGHTS.relative_to(ROOT))
        or set(index["books"]) != set(BOOKS)
    ):
        raise ValueError("Different volumes or weights")
    return ready["decision"], index, fit["state"]


def qualified(choice, task, edition):
    if task == "entry" and edition in BOOKS:
        return choice["entry"][edition] is True
    if task == "date" and edition == "ayto":
        return choice["date"] is True
    return False


@dataclass(frozen=True)
class Volume:
    title: str
    index: d.Directory
    data: bytes

    @classmethod
    def restore(cls, item, directory, data=None):
        if item.pdf.is_symlink() or item.original != directory.pdf:
            raise ValueError("Expected a local original edition")
        if data is None:
            data = library.source(item.pdf)
        if not isinstance(data, bytes) or pages.sha(data) != item.original:
            raise ValueError("Published volume changed")
        with library.pdf(data) as doc:
            if len(doc) != len(directory.details):
                raise ValueError("Inconsistent page count")
        return cls(item.name, directory, data)

    def render(self, n):
        if not 1 <= n <= len(self.index.details):
            raise ValueError("No such page")
        return library.reopen(self.data, n - 1)


class Desk:
    def __init__(self, net, editions, choice, pin):
        self.net = net
        self.editions = editions
        self.choice = choice
        self.release = pin

    @classmethod
    def load(cls, pin, *, items=None, collection=None):
        choice, index, state = records(pin)
        sources = {
            item.original: item
            for item in (books.personal() if items is None else items)
        }
        net = d.restore(WEIGHTS, state)
        editions = {}
        for k in BOOKS:
            pdf = index["books"][k]["pdf"]
            if pdf not in sources:
                raise ValueError("Missing registered edition")
            origin = sources[pdf]
            name = k + ".eqfields"
            directory = d.Directory.load(
                PRIVATE / name, index["files"][name], pdf, state
            )
            data = None if collection is None else collection.volumes[origin.name].data
            editions[k] = Volume.restore(origin, directory, data)
        return cls(net, editions, choice, pin)

    def details(self):
        return [
            dict(id=k, name=volume.title, count=len(volume.index.details), tasks=tasks)
            for k, volume in self.editions.items()
            if (
                tasks := [
                    task
                    for task in ("entry", "date")
                    if qualified(self.choice, task, k)
                ]
            )
        ]

    def __call__(self, question, *, edition, task):
        if not isinstance(edition, str) or not qualified(self.choice, task, edition):
            raise ValueError("Choose a verified dictionary and reading")
        return issue(
            self.net, self.editions[edition], question, edition, task, self.release
        )


def issue(net, volume, question, edition, task, release):
    """One unrestricted search in the named volume. No reserved page input."""
    start = monotonic()
    query = d.Request.take(net, question)
    index = volume.index
    loaded = monotonic()
    hit = index.ask(query)[d.PRIMARY]
    found = monotonic()
    out = d.deliver(index, net, query, hit, task, volume.render)
    record = out.record
    citation = None
    if hit.index is not None:
        spot = index.fields[hit.index]
        citation = dict(
            book=volume.title,
            number=spot.sheet,
            count=len(index.details),
            pdf=index.pdf,
            rgb=index.details[spot.sheet - 1]["rgb"],
            rank=None,
        )
    record.update(
        mode=task,
        citation=citation,
        edition=edition,
        release=release,
        seconds=dict(
            encode=loaded - start, search=found - loaded, copy=monotonic() - found
        ),
    )
    return out
