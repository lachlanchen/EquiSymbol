"""Score exact spelling, original page location and optical changes separately."""

from collections import defaultdict
from contextlib import ExitStack
import io
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance

from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
from research.visual_evidence.grade import Marks
from research.reading_windows import outcomes as o
from . import study as s, pictures as p, write as w, seal, estimates as est
from .study import c, old

GRADES = "judgments.gz"
UNKNOWN = chr(0)


def inputs(pin):
    check = s.read("seal", pin)
    assert check["verified"]
    book, runs = seal.chain(
        *(check[k] for k in ("pictures", "point", "region", "states"))
    )
    return check, book, runs, s.read("reserve", book["reserve"])


def letters():
    decoder = lexicon()
    return [decoder.known(g) or UNKNOWN for g in seal.basis()]


def evidence(letters, trace, raw):
    name = lexicon()
    seq = []
    photo = None
    for x, y, r, b, camera, _ in trace.tolist():
        if camera >= 0:
            seq.append(letters[camera])
        else:
            if photo is None:
                photo = Image.open(io.BytesIO(raw)).convert("RGBA")
            seq.append(
                name.known(Glyph.from_image(photo.crop((x, y, r, b)))) or UNKNOWN
            )
    assert len(seq) == len(trace) and all(len(x) == 1 for x in seq)
    return "".join(seq)


def gaps(text, boxes):
    result = []
    for j in range(1, len(text)):
        y = boxes[j - 1].center[1]
        h = boxes[j].center[1]
        if h != y:
            assert h > y
            result.append(((y + h) / 2, text[j - 1].isspace() or text[j].isspace()))
    return result


def matched(trace, breaks):
    inserted = trace[:, 5].nonzero()[0]
    taken = set()
    for at in inserted:
        a, b = trace[at - 1], trace[at + 1]
        for i, (mid, valid) in enumerate(breaks):
            if (
                i not in taken
                and valid
                and (a[1] + a[3]) / 2 < mid <= (b[1] + b[3]) / 2
            ):
                taken.add(i)
                break
    return (
        len(taken),
        len(inserted) - len(taken),
        sum(int(y) for _, y in breaks) - len(taken),
    )


def visual(trace, names, raw, text, breaks):
    predicted = evidence(names, trace, raw)
    assert UNKNOWN not in text
    a, b, k = matched(trace, breaks)
    target = o.spelling(text)
    return dict(
        marks=len(text),
        visible=len(target),
        read=len(predicted),
        holes=predicted.count(UNKNOWN),
        edits=distance(text, predicted),
        ink_edits=distance(target, o.spelling(predicted)),
        inserted=a + b,
        good_gaps=a,
        bad_gaps=b,
        missed_gaps=k,
    )


def runs(book, released, targets):
    older = seal.reference("general")
    typed = seal.reference("joint")
    bank = letters()
    fields = {v: (p.printing.Print(v), p.Other(v)) for v in s.LANG}
    streams = {k: s.rows(v, w.files(k)[0]) for k, v in released.items()}
    checked = {}
    with ExitStack() as stack:
        zips = {
            k: stack.enter_context(ZipFile(s.file(v, w.files(k)[1])))
            for k, v in released.items()
            if k in s.ARMS
        }
        raw = stack.enter_context(ZipFile(s.file(book, p.BOOK)))
        for i, (r, g) in enumerate(
            zip(s.rows(book, p.INDEX), s.rows(targets, "targets.gz"), strict=True)
        ):
            assert r["id"] == g["id"] and r["panel"] == g["panel"]
            assert g["absent"] == (not g["sites"])
            text = r["passage"]
            lang = r["language"]
            panel = r["panel"]
            pages = p.sheets(*fields[lang], text)
            for form in s.VIEWS:
                encoded, shape, places, missing = pages[form]
                assert raw.read(r["images"][form]) == encoded
                marks = Marks(places, shape)
                breaks = gaps(text, places)
                laws = {}
                for arm, stream in streams.items():
                    if arm not in s.ARMS:
                        if form != "clean":
                            continue
                        if panel == "previous":
                            reply = (
                                typed[r["id"], "typed"]
                                if arm == "typed"
                                else older[r["id"], "clean"]
                            )
                        else:
                            reply = next(stream)
                    else:
                        reply = next(stream)
                    assert reply["id"] == r["id"] and reply["image"] == (
                        c.digest(text) if arm == "typed" else r["images"][form]
                    )
                    item = o.result(arm, reply, text, g["sites"], marks)
                    if arm in s.ARMS:
                        key = arm, r["group"], form
                        token = reply.get("optical")
                        if key not in checked:
                            if token is not None:
                                blob = zips[arm].read(token)
                                assert c.digest(blob) == token
                                trace = np.frombuffer(blob, "<i4").reshape(-1, 6)
                            else:
                                trace = np.empty((0, 6), np.int32)
                            checked[key] = (
                                token,
                                visual(trace, bank, encoded, text, breaks),
                            )
                        h, a = checked[key]
                        assert token == h
                        item["visual"] = a
                    laws[arm] = item
                yield dict(
                    id=r["id"],
                    language=lang,
                    panel=panel,
                    group=r["group"],
                    view=form,
                    absent=g["absent"],
                    laws=laws,
                )
            if i % 128 == 127:
                print(i + 1, len(checked), flush=True)
        assert all(next(available, None) is None for available in streams.values())


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "estimates.py",
        s.R / "seal.py",
        s.path("seal"),
        old.R / "outcomes.py",
        old.path("result"),
        "research/visual_evidence/grade.py",
        "radial/ilm/tokens.py",
    )
    seal_doc, book, released, targets = inputs(pin)
    answers = list(runs(book, released, targets))
    assert len(answers) == book["questions"] * len(s.VIEWS)
    groups = defaultdict(list)
    for row in answers:
        groups[row["panel"], row["language"], row["view"]].append(row)
    stats = {
        k: {v: {j: est.study(groups[k, v, j]) for j in s.VIEWS} for v in s.LANG}
        for k in s.PANELS
    }
    decision = est.qualify(stats, targets["confirmed"])
    orig = old.read("result", s.EARLY)
    short = {
        lang: dict(
            calculation=orig["times"][lang]["clean"]["paired"]["joint-general"],
            eligible=orig["decision"]["systems"]["joint"]["hundred"]["earlier"],
        )
        for lang in s.LANG
    }
    print(decision, flush=True)
    files = {GRADES: c.rows(s.W / GRADES, answers)}
    s.finish(
        "result",
        t,
        b,
        files=files,
        seal=pin,
        stats=stats,
        decision=decision,
        seed=s.SEED,
        draws=10000,
        panels=targets["confirmed"],
        reference_times=short,
        references=len(answers),
        optical=seal_doc["audit"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
