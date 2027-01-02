"""Verify all deposits, physical evidence and donor addresses before any meaning key."""

from collections import Counter, defaultdict
from io import BytesIO
import sys
from zipfile import ZipFile
from PIL import Image
from equisymbol.letter_parts import alphabet as a, marks
from equisymbol.paired_stream import PairedStrip
from research.answer_runs import verify, emit
from research.letter_parts import print_pages as pb, reopen as prior
from . import replies, capture, study as s
from .study import c


def geometry(raw, packet, record, bank):
    sheet = PairedStrip.loads(packet)
    assert bank.show(sheet.reading.cells) == record["labels"]
    trail = record["trail"]
    with Image.open(BytesIO(raw)) as source:
        source = source.convert("RGBA")
    assert (
        c.digest(source.tobytes()) == trail["image"]
        and list(source.size) == trail["size"]
    )
    original = sheet.original.cells
    reading = sheet.reading.cells
    width, height = source.size
    cuts = trail["cuts"]
    assert len(original) == len(reading) == len(cuts)
    line_start = 0
    separators = 0
    last = 0
    for i, (box, note) in enumerate(
        zip(trail["regions"], trail["frames"], strict=True)
    ):
        left, top, right, bottom = box
        assert 0 <= left < right <= width and last <= top < bottom <= height
        last = bottom
        if i:
            assert (
                cuts[line_start] is None
                and original[line_start] == reading[line_start] == bank.glyphs[" "]
            )
            line_start += 1
            separators += 1
        edge = left
        old_t = 0
        assert note["decisions"]
        for code, at, to in note["decisions"]:
            assert 1 <= code <= a.OTHER and old_t <= at < to <= note["frames"]
            old_t = to
        actual = [k for k, _, _ in note["decisions"]]
        emitted = note["spaced"]
        expected = a.IDS[" "]
        assert [k for k in actual if k != expected] == [
            k for k in emitted if k != expected
        ]
        assert (
            len(emitted) == len(actual) + note["added"]
            and note["eligible"] >= note["added"] >= 0
        )
        pos = 0
        for code in emitted:
            assert pos < len(actual)
            inserted = code == expected and code != actual[pos]
            if not inserted:
                assert code == actual[pos]
                pos += 1
            x, y, u, v = cuts[line_start]
            assert x == edge < u <= right and (y, v) == (top, bottom)
            glyph = original[line_start]
            piece = source.crop((x, y, u, v))
            assert (
                glyph.width == u - x
                and glyph.height == v - y
                and glyph.rgba == piece.tobytes()
            )
            assert reading[line_start] == (
                glyph if code == a.OTHER else bank.glyphs[a.SYMBOLS[code - 1]]
            )
            if inserted:
                assert piece.width >= 1 and piece.height >= 1
            edge = u
            line_start += 1
        assert edge == right and pos == len(actual)
    assert line_start == len(cuts)
    return len(cuts) - separators


def get_camera(doc):
    pictures = s.read("print", doc["print"])
    articles = s.read("population", doc["population"])
    assert pictures["population"] == doc["population"]
    rows = list(s.rows(articles, pb.r.PAGES))
    lookup = {}
    traces = iter(s.rows(doc, capture.TRACES))
    sheets = iter(s.rows(doc, capture.READINGS))
    seen = set()
    count = Counter()
    bank = marks.palette()
    assert bank.signature() == doc["palette"]
    with ZipFile(s.file(pictures, pb.PIXELS)) as photos, ZipFile(
        s.file(doc, capture.PACKETS)
    ) as archive:

        def payload(key):
            seen.add(key + ".eqr")
            return pb.contents(archive, key, "eqr")

        stack = ((v, face) for v in rows for face in pb.r.FACES)
        for i, ((v, face), img) in enumerate(
            zip(stack, s.rows(pictures, pb.ROSTER), strict=True)
        ):
            assert (
                all(v[key] == img[key] for key in ("lang", "rank"))
                and img["face"] == face
            )
            for mode in capture.BOTH:
                call = next(sheets)
                assert call["mode"] == mode and all(
                    call[x] == img[x] for x in ("rank", "lang", "face")
                )
                lookup[v["rank"], mode, face] = call
                for tag in pb.FIELDS:
                    record = next(traces)
                    assert (
                        record["kind"] == tag
                        and record["face"] == face
                        and record["rank"] == v["rank"]
                    )
                    assert record["mode"] == mode and record["source"] == img[tag]
                    assert record["packet"] == call[tag]
                    raw = pb.contents(photos, img[tag], "png")
                    if not call[tag]:
                        assert (
                            record["error"]
                            and record["trail"] is None
                            and record["labels"] is None
                        )
                        count[mode + "_missing"] += 1
                    else:
                        assert record["error"] is None
                        count[mode + "_crops"] += geometry(
                            raw, payload(call[tag]), record, bank
                        )
                        count[mode + "_fields"] += 1
            if (i + 1) % 128 == 0:
                print("originals", i + 1, len(rows) * 2, flush=True)
        assert next(traces, None) is None
        for v, req in zip(rows, sheets, strict=True):
            assert req["face"] == "" and req["mode"] == "typed"
            assert v["rank"] == req["rank"] and v["lang"] == req["lang"]
            lookup[v["rank"], "typed", ""] = req
            for tag in pb.FIELDS:
                sheet = PairedStrip.loads(payload(req[tag]))
                assert sheet == bank.typed(v[tag])
                count["typed_cells"] += len(sheet)
        assert len(seen) == doc["unique"] == len(archive.namelist()) and seen == set(
            archive.namelist()
        )
    for arm in capture.BOTH:
        assert count[arm + "_crops"] == doc["new"][arm]["placed"]
    return rows, lookup, count


def roster(articles, lookup):
    """Rebuild each address independently, without calling the generator's schedule."""
    by_lang = defaultdict(list)
    for r in articles:
        by_lang[r["lang"]].append(r["rank"])
    for row in articles:
        key = row["rank"]

        def expected(mode, face, source, read):
            left, right = lookup[source, read, face], lookup[key, read, face]
            return dict(
                rank=key,
                source=source,
                p=left["p"],
                q=right["q"],
                lang=row["lang"],
                mode=mode,
                face=face,
            )

        yield expected("typed", "", key, "typed")
        series = by_lang[row["lang"]]
        nxt = series[(series.index(key) + 1) % len(series)]
        assert nxt != key and len(series) == len(set(series))
        for face in pb.r.FACES:
            for m in ("parts", "peak", "gaps"):
                yield expected(m, face, key, m)
            yield expected("displaced", face, nxt, "gaps")


def main(pin):
    t, b = s.begin(
        "reopen",
        s.R / "reopen.py",
        prior.s.R / "reopen.py",
        s.R / "replies.py",
        s.path("replies"),
        "research/answer_runs/verify.py",
    )
    answers = s.read("replies", pin)
    doc = s.read("capture", answers["capture"])
    articles, lookup, fields = get_camera(doc)
    old, wide, meta = replies.lp.alphabet_pair()
    assert answers["alphabet"] == meta
    physical = prior.verify_spectrum(wide)
    stats = Counter()
    missing = Counter()
    seen = set()
    rows = s.rows(answers, replies.DECISIONS)
    expected = roster(articles, lookup)
    sites = replies.examples(doc, wide)
    groups = Counter()
    with ZipFile(s.file(answers, replies.PACKETS)) as z:

        def recover(key):
            seen.add(key + ".eqr")
            return pb.contents(z, key, "eqr")

        for i, (spec, site, actual) in enumerate(
            zip(expected, sites, rows, strict=True)
        ):
            assert site[0] == spec and all(actual[k] == v for k, v in spec.items())
            fields_expected = emit.fields(site[1], Counter())
            assert all(actual[k] == v for k, v in fields_expected.items())
            groups[actual["mode"]] += 1
            if actual["missing"]:
                assert actual["reply"] is None
                missing[actual["missing"]] += 1
            else:
                assert site[1].within
                reply = actual["reply"]
                verify.check(site, recover, reply, "page", wide, stats, None)
                if reply["packet"]:
                    assert wide.observed(recover(reply["packet"])) == wide.observed(
                        recover(reply["quote"])
                    )
            if (i + 1) % 384 == 0:
                print("reopened", i + 1, answers["total"], flush=True)
        assert len(seen) == answers["unique"] == len(z.namelist()) and seen == set(
            z.namelist()
        )
    assert (
        sum(groups.values())
        == answers["total"]
        == stats["sealed"] + sum(missing.values())
        == len(articles) * 9
    )
    assert (
        stats["sealed"] == answers["stats"]["issued"]
        and stats["written"] == stats["citations"]
    )
    print("verified", fields, stats, missing, flush=True)
    s.finish(
        "reopen",
        t,
        b,
        answers=pin,
        capture=answers["capture"],
        population=doc["population"],
        groups=groups,
        fields=fields,
        checks=stats,
        missing=missing,
        inventory=physical,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
