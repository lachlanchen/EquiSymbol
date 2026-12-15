"""Check printed regions, photographic provenance and whole title addresses before reduction."""

from hashlib import sha256
from functools import lru_cache
import struct

from rapidfuzz.distance import Levenshtein

from radial.ilm.paper import BookInput, photo
from radial.ilm.tokens import lexicon
from radial.stream_scroll import Address
from equisymbol.optics import press
from research.line_eye import run, sources as data, typed, reading
from research import score_ilm_screens as previous
from research.stream_legend import read, sha
from research.stream_exam_kit import load_rows

EARLY = "f029002151de6505e993fae0598dee300524a9cd14dd5aad748cec87f49c9bfd"
ARMS = run.train.net.METHODS


def digest(parts):
    h = sha256(b"folio/1")
    for cell in parts:
        h.update(cell)
    return h.hexdigest()


def cell_hash(g):
    return bytes.fromhex(g.digest)


def subtract(a, b):
    """The same insertion, deletion or substitution cost for every position. -1 denotes a hole."""
    return int(Levenshtein.distance(a, b))


def title(ref, tape):
    slot, errors = Address.receive(bytes.fromhex(ref["address"]))
    assert not any(errors) and slot.pack().hex() == ref["address"]
    i, j = slot.left, slot.right
    assert 0 <= i < j <= len(tape) and i == ref["left"] and j == ref["right"]
    assert digest(tape) == ref["question"] and digest(tape[i:j]) == ref["title"]
    return i, j


class Audit:
    def __init__(self, typed_pin):
        layer = BookInput("trained")
        self.layer = layer
        alphabet = layer.stream(" ").blind().cells + press().cells
        self.symbols = tuple(cell_hash(g) for g in alphabet)
        names = tuple(lexicon().known(g) for g in alphabet)
        self.lookup = {h: ord(c) for h, c in zip(self.symbols, names, strict=True) if c is not None}
        assert self.lookup[self.symbols[0]] == 32
        assert sha(previous.RESULT) == EARLY
        info = read(previous.RESULT)
        self.queries = data.old.panel.inputs(data.old.PANEL)
        self.earlier = previous.old.sources()
        self.grades = list(load_rows(previous.GRADES, info["grades"]))
        _, _, self.history = previous.prior.verified(previous.OLD)
        assert len(self.grades) == 2048
        ref = data.enroll.authorize(data.PAGES)
        self.labels = list(load_rows(data.enroll.LABELS, ref["labels"]))
        self.canonical = list(typed.selections(typed_pin))
        self.q = list(data.text_inputs())
        self.panel = data.load(run.train.BROWSER)
        form = read(reading.NOTE)
        self.books = form["cases"]
        self.words = list(load_rows(reading.TEXT, form["references"]))
        assert len(self.q) == len(self.canonical) == 1024 and len(self.labels) == 512
        assert len(self.words) == len(self.books) == 312
        for row, entry in zip(ref["cases"], self.labels, strict=True):
            assert row["record"] == entry["record"] and row["family"] == data.enroll.h(entry["family"])
            assert len(entry["head"]) == 1

    @lru_cache(maxsize=2048)
    def forms(self, text):
        return tuple(map(cell_hash, self.layer.stream(text).cells))

    def answer(self, cohort, i, face, key):
        if cohort == "paragraph":
            row = self.books[i]
            text = self.words[i]["text"]
            assert sha256(text.encode()).hexdigest() == row["key"] and row["views"][face]["png"] == key
            return (
                dict(
                    unit=i,
                    group=row["group"],
                    split="val",
                    language="mixed",
                    missing=row["views"][face]["missing"],
                    outside=row["outside"],
                ),
                text,
                None,
                None,
            )
        if cohort == "earlier":
            r = self.queries[i]
            assert r["index"] == i // 4
            text = r["question"]
            saved = self.grades[i * 2 + list(data.old.FONTS).index(face)]
            assert saved["example"] == i and saved["face"] == face and saved["src"] == key
            record = self.earlier[i // 4][0]
            use = self.history[i]
            readout = use["reference"]
            past = saved["phase"]["working"]
            aux = dict(
                previous=past["correct"],
                previous_title=past["right_title"],
                previous_present=past["visible"],
                raw=saved["phase"]["raw"]["correct"],
            )
            lang = r["language"]
            split = "reused"
            unit = i // 4
        else:
            r = self.panel["cases"][i]
            assert r["png"] == key and r["face"] == face
            plan, text = self.q[i // 2]
            assert all(r[k] == v for k, v in plan.items())
            unit = i // 4
            assert unit == r["ordinal"] + 256 * (r["split"] == "test")
            record = self.labels[unit]
            assert record["ordinal"] == r["ordinal"] and record["split"] == r["split"]
            use = self.canonical[i // 2]
            assert all(use[k] == v for k, v in plan.items())
            readout = use["reference"]
            split = r["split"]
            lang = r["language"]
            aux = dict(fit=record["fit"], both_new=record["new"] == 2, fallback=r["absent_both"])
        head = record["head"]
        assert len(head) == 1 and head in text and lang in (0, 1)
        typed_stream = self.forms(text)
        a, b = title(readout, typed_stream)
        target = self.forms(head)[0]
        correct = typed_stream[a:b] == (target,)
        if cohort == "earlier":
            assert saved["typed"] == correct == (use["visit"]["record"] == record["record"])
        return (
            dict(unit=unit, split=split, language=("en", "zh")[lang], typed=correct, **aux),
            text,
            target,
            record["record"],
        )

    def scores(self, text, desired, expected, image, row):
        status = row["status"]
        success = status == "ok"
        result = dict(status=status)
        points = []
        raw = []
        if success:
            assert (
                row["source"] == sha256(image.tobytes()).hexdigest() and list(image.size) == row["size"]
            )
            for _, boxes in row["rectangles"]:
                for box in boxes:
                    left, t, r, b = box
                    assert 0 <= left < r <= image.width and 0 <= t < b <= image.height
                    raw.append(
                        sha256(struct.pack("<II", r - left, b - t) + image.crop(box).tobytes()).digest()
                    )
                    points.append(box)
            assert raw and len(raw) == len(row["letters"]) and digest(raw) == row["raw"]
        target = list(map(ord, text))
        strip = [c for c in target if not chr(c).isspace()]
        for name, k in (("direct", 8), ("working", 10)):
            pics = []
            for h, c in zip(row.get("letters", []), raw, strict=True):
                if k == 10:
                    opt = h[11]
                    assert h[10] == (opt[0] + 1 if opt is not None and opt[-1] > 0 else h[8])
                pics.append(self.symbols[h[k]] if h[k] is not None else c)
            meta = row.get(name, {})
            if success:
                assert digest(pics) == meta["ink"]
            seen = [self.lookup.get(h, -1) for h in pics]
            compact = [c for c in seen if c == -1 or not chr(c).isspace()]
            out = dict(
                errors=subtract(target, seen),
                compact_errors=subtract(strip, compact),
                exact=target == seen,
                compact_exact=strip == compact,
                holes=seen.count(-1),
            )
            if desired is not None:
                out.update(
                    visible=desired in pics,
                    full=tuple(pics) == self.forms(text),
                    title=False,
                    record=False,
                    too_long=len(pics) > run.LIMIT,
                )
                if success and not out["too_long"]:
                    assert meta["status"] == "ok"
                    a, b = title(meta["reference"], pics)
                    assert digest(raw[a:b]) == meta["crop"] and points[a:b] == meta["boxes"]
                    out["title"] = pics[a:b] == [desired]
                    if row["cohort"] == "earlier":
                        out["record"] = meta["entry"] == expected
                        assert not out["record"] or out["title"]
                elif success:
                    assert meta["status"] == "too_long"
            result[name] = out
        return dict(
            **result,
            regions=len(raw),
            fallback=sum(int(h[9]) for h in row.get("letters", [])),
            moved=sum(h[8] != h[10] for h in row.get("letters", [])),
            raw_count=len(target),
            compact_count=len(strip),
        )


def grade(pin, typed_pin):
    # Authenticate *all* independent outputs and both styles before opening any labels.
    manifest = run.seal(pin)
    audit = Audit(typed_pin)
    for j, (item, *rows) in enumerate(
        zip(run.roster(), *(run.records(manifest, a) for a in ARMS), strict=True)
    ):
        cohort, i, face, key, raw = item
        bind = run.signature(cohort, i, face, key)
        assert all(all(row[k] == v for k, v in bind.items()) for row in rows)
        meta, text, desired, expected = audit.answer(cohort, i, face, key)
        image = photo(raw)
        conditions = {
            name: audit.scores(text, desired, expected, image, row)
            for name, row in zip(ARMS, rows, strict=True)
        }
        yield dict(**bind, **meta, answers=conditions)
        if (j + 1) % 256 == 0:
            print("verified", j + 1, flush=True)
