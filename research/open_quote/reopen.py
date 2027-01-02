"""Read the emitted cells through the complete alphabets only after sealing both sets."""

from collections import Counter, defaultdict
from zipfile import ZipFile
import sys

from equisymbol.ink_translation.addresses import pixels
from equisymbol.paired_stream import PairedStrip
from equisymbol.full_script import alphabet
from equisymbol.open_quote.pages import Book, CAP
from research.answer_runs import study as old, emit as earlier, verify
from research.letter_parts import study as latin, replies
from research.full_script import study as named, responses
from . import emit, panel, study as s
from .study import c

SET = ("barrier", "frozen", "shared", "free", "named")
DATA = "observed.jsonl.gz"


def rebuild(book, page, question):
    index = {}
    unknown = set()

    def field(blob):
        out = []
        for g in PairedStrip.loads(blob).reading.cells:
            n = book.base.ink.inverse.get(pixels(g))
            if n is None:
                k = (g.width, g.height, g.rgba)
                unknown.add(k)
                if len(index) < CAP:
                    index.setdefault(k, len(index) + book.first)
                n = index.get(k, 1)
            out.append(n)
        return tuple(out)

    pp = field(page)
    qq = field(question)
    return pp, qq, index, len(unknown) - len(index)


def metadata(row, book, left, right):
    p, q, table, extra = rebuild(book, left, right)
    view = book.open(left, right)
    sample = view.inspect(left, right)
    assert (sample.page, sample.question) == (p, q)
    assert sample.line == book.line(p, q)
    assert (
        (view.overflow, len(view.physical))
        == (extra, len(table))
        == (row["overflow"], row["active"])
    )
    for i, g in enumerate(view.physical):
        assert table[g.width, g.height, g.rgba] == i + book.first
    prior = book.base.inspect(left, right)
    assert row["available"] == prior.within and row["barriers"] == prior.blocked()
    assert row["fixed"] == len(prior.line) and row["positions"] == len(sample.line)
    assert sample.within == (row["missing"] is None)
    return view, sample, prior


def show(bank, raw):
    keys = bank.observed(raw)
    assert len(keys) == len(PairedStrip.loads(raw))
    return "".join(bank.ink.names[k] if k >= 2 else "\ufffc" for k in keys)


def reply(answer, unavailable):
    if not answer:
        assert unavailable in ("input", "width")
        return dict(
            error=unavailable,
            text="",
            status="missing",
            stop=None,
            interval=None,
            matches=0,
            glyphs=0,
            local=0,
            unread=0,
            packet=None,
            quote=None,
        )
    assert not unavailable
    return dict(
        error=None,
        local=0,
        unread=0,
        **{
            k: answer[k]
            for k in (
                "text",
                "status",
                "interval",
                "matches",
                "glyphs",
                "stop",
                "packet",
                "quote",
            )
        },
    )


def validate(book, full, row, z, archive, seen, stats):
    p, q = panel.get(z, row["p"]), panel.get(z, row["q"])
    if p and q:
        view, sample, prior = metadata(row, book, p, q)
    else:
        assert not row["arms"] and row["missing"] == "input" and not row["active"]

    def get(key):
        seen.add(key + ".eqr")
        return panel.get(archive, key)

    out = {}
    for arm, value in row["arms"].items():
        fixed = arm == "barrier"
        tape, x = (book.base, prior) if fixed else (view, sample)
        assert x.within and (fixed or row["active"])
        verify.check((row, x, p), get, value, "page", tape, stats[arm], None)
        item = reply(value, None)
        out[arm] = item
        raw = value["packet"]
        plain = get(raw) if raw else None
        text = show(full, plain) if plain else ""
        glyphs = tuple(tape.ink.reopen(plain)) if plain else ()
        assert len(text) == value["glyphs"] == len(glyphs)
        if fixed:
            assert text == item["text"]
            continue
        assert all(
            max(k["action"], k["free"]) < book.offset + row["active"]
            for k in value["decisions"]
        )
        local = sum(i >= book.first for i in glyphs)
        assert local == sum(k["action"] >= book.offset for k in value["decisions"])
        assert value["register"] == dict(
            size=row["active"], overflow=row["overflow"], returned=local
        )
        assert item["text"] == "".join(
            v if i < book.first else "\ufffc" for i, v in zip(glyphs, text, strict=True)
        )
        lost = text.count("\ufffc")
        assert lost <= local
        item.update(local=local, unread=lost, text=text)
        stats[arm].update(
            unknown=lost,
            local=local,
            containing=int(local > 0),
            types=len({i for i in glyphs if i >= book.first}),
        )
    return out


def baseline(tag, earlier_pin, wide_pin, latin_pin, proof):
    if tag == "earlier":
        a = old.read("outputs", earlier_pin)
        b = named.read("responses", wide_pin)
        assert a["camera"] == b["camera"] == proof and b["outputs"] == earlier_pin
        for orig, rec in zip(
            old.rows(a, earlier.BOOK), named.rows(b, responses.RECORDS), strict=True
        ):
            assert orig["index"] == rec["index"]
            yield (
                (orig["page"], orig["question"]),
                reply(orig["arms"].get("trained_page"), orig["missing"]),
                reply(rec["reply"], "width" if rec["missing"] else None),
            )
    else:
        doc = latin.read("replies", latin_pin)
        assert doc["capture"] == proof
        for v in latin.rows(doc, replies.DECISIONS):
            if v["mode"] == "parts":
                yield (v["p"], v["q"]), None, reply(v["reply"], v["missing"])


def complete(row, out, prior, named):
    if prior is None:
        assert row["panel"] == "letters"
        if "barrier" not in out:
            assert not row.get("available")
            out["barrier"] = reply(
                None, "input" if row["missing"] == "input" else "width"
            )
    else:
        assert row["panel"] == "earlier" and "barrier" not in out
        out["barrier"] = prior
    out["named"] = named
    for arm in emit.ARMS:
        if not row["active"]:
            assert arm not in out
            out[arm] = out["barrier"]
        elif row["missing"]:
            assert arm not in out
            out[arm] = reply(None, row["missing"])
    assert set(out) == set(SET)
    return out


def main(pin, a, b, letter_pin):
    t, hashes = s.begin(
        "reopen",
        *emit.CODE,
        s.R / "reopen.py",
        old.R / "verify.py",
        named.R / "responses.py",
        latin.R / "replies.py",
        "equisymbol/letter_parts/marks.py",
        c.check(s.path("rename"), pin),
        c.check(old.path("outputs"), a),
        c.check(named.path("responses"), b),
        c.check(latin.path("replies"), letter_pin),
        "tests/test_open_recovery.py",
    )
    swap = s.read("rename", pin)
    doc = s.read("responses", swap["responses"])
    records = list(s.rows(doc, emit.BOOK))
    plan = s.read("panel", doc["panel"])
    roster = list(s.rows(plan, panel.INPUTS))
    for x, v in zip(roster, records, strict=True):
        assert x == {k: o for k, o in v.items() if k != "arms"}
    small, large, _ = replies.alphabet_pair()
    medium = alphabet.expand(small)
    seen = set()
    report = {}
    output = []
    with ZipFile(s.file(doc, emit.ZIP)) as archive:
        for tag, (tape, full) in zip(
            panel.PANELS, ((small, medium), (medium, large)), strict=True
        ):
            key = plan["receipts"][tag]
            book = Book(tape)
            counts = defaultdict(Counter)
            sample = emit.bind(records, tag)
            with panel.library(tag, key) as z:
                for row, (left, prior, control) in zip(
                    sample, baseline(tag, a, b, letter_pin, key), strict=True
                ):
                    assert left == (row["p"], row["q"])
                    results = validate(book, full, row, z, archive, seen, counts)
                    arms = complete(row, results, prior, control)
                    output.append(
                        dict(
                            panel=tag,
                            index=row["index"],
                            active=row["active"],
                            arms=arms,
                        )
                    )
                    if row["index"] % 200 == 0:
                        print(tag, row["index"], flush=True)
            for arm, previous in doc["comparisons"][tag]["arms"].items():
                now = counts[arm]
                assert (now["sealed"], now["ink"], now["decisions"]) == (
                    previous["issued"],
                    previous["marks"],
                    previous["steps"],
                )
                assert now["containing"] == previous.get("quotes_local", 0)
                if arm == "shared":
                    assert now["containing"] == swap["checks"][tag]["available"]
            report[tag] = dict(counts)
            print(tag, report[tag], flush=True)
        assert seen == set(archive.namelist()) and len(seen) == doc["distinct"] == len(
            archive.namelist()
        )
    assert len(output) == len(records) == 2678
    files = {DATA: c.rows(s.W / DATA, output)}
    s.finish(
        "reopen",
        t,
        hashes,
        responses=swap["responses"],
        rename=pin,
        earlier=a,
        named=b,
        letters=letter_pin,
        files=files,
        rows=len(output),
        unique=len(seen),
        checks=report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
