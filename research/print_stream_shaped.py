"""Commit the selected visible inputs. No reading model or answers are loaded."""

from __future__ import annotations
from collections import Counter, deque
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo
import numpy as np
from radial.stream_folio import Folio
from radial.stream_shaping import Shaper
from research import reserve_stream_shaped as data, screen_stream_shaped as guard
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from radial.stream_selection_base import lexicon

PUBLIC = data.PUBLIC
PRIVATE = data.PRIVATE
ROSTER = PUBLIC / "roster.json"
PACKET = PRIVATE / "pictures.zip"
HISTORY = PRIVATE / "layout.json"
PROGRAM = "research/print_stream_shaped.py"
CAP = 64


def verified(pin):
    if not __debug__ or not pin or sha(guard.RECEIPT) != pin:
        raise ValueError("Need an external overlap audit")
    summary = read(guard.RECEIPT)
    assert summary["bindings"] == guard.authorize(guard.SIGNED)
    assert sha(guard.CLOSED) == summary["witnesses"]
    flags = read(guard.CLOSED)["flags"]
    proposals = read(data.OPTIONS)
    assert len(flags) == len(proposals) + 513
    assert guard.cohort(proposals, flags[: len(proposals)]) == summary["candidates"]
    return proposals, flags[: len(proposals)]


def choose(proposals, excluded):
    order = data.LANGUAGES
    rows = {lang: deque() for lang in order}
    for r, x in zip(proposals, excluded, strict=True):
        if not x:
            rows[r["language"]].append(r)
    for q in rows.values():
        assert list(q) == sorted(q, key=lambda x: x["rank"])
        assert len(set(x["group"] for x in q)) == len(q)
    counts = {lang: dict(eligible=len(rows[lang]), shared=0, enrolled=0) for lang in order}
    selected = []
    used = set()
    for turn in range(CAP):
        for lang in order:
            current = rows[lang]
            while current and current[0]["group"] in used:
                current.popleft()
                counts[lang]["shared"] += 1
            if current:
                x = current.popleft()
                used.add(x["group"])
                selected.append(x)
                counts[lang]["enrolled"] += 1
    assert len(selected) == len(used)
    return counts, selected


def frame(archive, ink):
    name = ink.fingerprint + ".png"
    if name not in archive.NameToInfo:
        raw = ink.framed(columns=min(len(ink), 32))
        archive.writestr(ZipInfo(name), raw)
    else:
        raw = archive.read(name)
    if Folio.read(raw) != ink:
        raise ArithmeticError("Input did not survive the pixel frame")


def line(engine, archive, joint, text, digest, width):
    shaped, (a, b) = engine.compare(text)
    cells = shaped.cells
    assert cells.fingerprint == digest and len(cells) == width
    assert shaped.recover(0, cells) == text
    assert cells == cells.strip_labels() and 1 <= len(cells) <= 960
    frame(archive, cells)
    diff = np.abs(a.astype(int) - b)
    return dict(
        cells=width,
        scalars=len(text),
        graphemes=shaped.graphemes,
        grouped=sum(hi - lo > 1 for lo, hi in zip(shaped.offsets, shaped.offsets[1:])),
        rtl=shaped.rtl_cells,
        glyphs=shaped.glyphs,
        fonts=shaped.fonts,
        anonymous=sum(joint.known(g) is None for g in cells.cells),
        exact_line=not bool(diff.any()),
        pixels=a.size,
        changed=int((diff != 0).sum()),
        ink=int(a.sum()),
        absolute_difference=int(diff.sum()),
        peak_difference=int(diff.max()),
        nonzero=int(np.count_nonzero(a)),
        correspondence=shaped.correspondence,
    )


def aggregate(results):
    entries = [rep for page in results for rep in page["measurements"]]
    if not entries:
        return dict(lines=0)
    fonts = Counter(font for x in entries for font in x["fonts"])
    metrics = {
        k: sum(row[k] for row in entries)
        for k in entries[0]
        if k not in ("peak_difference", "fonts", "correspondence")
    }
    return dict(
        lines=len(entries),
        **metrics,
        fonts=fonts,
        peak_difference=max(x["peak_difference"] for x in entries),
        ink_relative_error=metrics["absolute_difference"] / metrics["ink"],
        max_line_relative_error=max(x["absolute_difference"] / x["ink"] for x in entries),
    )


def commit(r):
    return dict(
        language=r["language"],
        rank=r["rank"],
        group=r["group"],
        paragraph=r["ink"],
        questions=[x["ink"] for x in r["queries"]],
        lengths=[r["length"]] + [x["length"] for x in r["queries"]],
        source=data.signature(r["context"]),
        queries=[data.signature(x["query"]) for x in r["queries"]],
        address=data.signature([r["address"], [x["id"] for x in r["queries"]]]),
    )


def checked(pin):
    if not __debug__ or not pin or sha(ROSTER) != pin:
        raise ValueError("Use an external original roster digest")
    card = read(ROSTER)
    assert card["renderer"] == sha(PROGRAM) and card["protocol"] == data.RULE
    assert sha(PACKET) == card["packet"] and sha(HISTORY) == card["layouts"]
    assert sha(guard.RECEIPT) == card["overlap"] and sha(data.CANDIDATES) == guard.SIGNED
    rows = card["rows"]
    assert all(len(x["questions"]) == 2 for x in rows) and len({x["group"] for x in rows}) == len(rows)
    names = {x + ".png" for r in rows for x in [r["paragraph"], *r["questions"]]}
    with ZipFile(PACKET) as z:
        assert set(z.namelist()) == names and len(z.namelist()) == len(names)
    return card


def selected(pin):
    card = checked(pin)
    counts, rows = choose(*verified(card["overlap"]))
    assert counts == card["counts"] and [commit(r) for r in rows] == card["rows"]
    return rows


def inputs(pin):
    # Only anonymous packet keys are passed on. No text, position clues or
    # language, including in the nominal view field used for erasure controls.
    card = checked(pin)
    return [
        dict(index=2 * i + k, source=r["paragraph"], question=q, view="mixed")
        for i, r in enumerate(card["rows"])
        for k, q in enumerate(r["questions"])
    ]


def resolve(archive, row):
    def get(key):
        page = Folio.read(archive.read(key + ".png"))
        if page.fingerprint != key or page.strip_labels() != page:
            raise ValueError("Changed source image")
        return page

    question, page = get(row["question"]), get(row["source"])
    assert len(question) + len(page) <= 960
    return question, page


def main(pin):
    start = perf_counter()
    root = cpu()
    if any(p.exists() for p in (ROSTER, HISTORY, PACKET)):
        raise FileExistsError("Keep enrolled sources")
    counts, rows = choose(*verified(pin))
    engine = Shaper()
    _, joint = lexicon()
    history = []
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        path = Path(tmp) / "pictures.zip"
        with ZipFile(path, "x") as archive:
            for r in rows:
                parts = [(r["context"], r["ink"], r["length"])] + [
                    (q["query"], q["ink"], q["length"]) for q in r["queries"]
                ]
                lines = [line(engine, archive, joint, *args) for args in parts]
                history.append(dict(language=r["language"], rank=r["rank"], measurements=lines))
        # Reopen the finished ZIP and verify the complete anonymous route.
        with ZipFile(path) as archive:
            for r in rows:
                for q in r["queries"]:
                    a, b = resolve(archive, dict(question=q["ink"], source=r["ink"]))
                    assert len(a) == q["length"] and len(b) == r["length"]
            assert not archive.testzip()
        path.rename(PACKET)
    write(HISTORY, history)
    audit = {lang: aggregate([p for p in history if p["language"] == lang]) for lang in data.LANGUAGES}
    stages = aggregate(history)
    report = dict(
        protocol=data.RULE,
        overlap=pin,
        renderer=sha(PROGRAM),
        counts=counts,
        packet=sha(PACKET),
        layouts=sha(HISTORY),
        lines=stages,
        by_language=audit,
        rows=[commit(r) for r in rows],
        cost=receipt(root, start),
    )
    assert report["cost"]["seconds"] < 5400 and not report["cost"]["swap_bytes"]
    write(ROSTER, report)
    assert checked(sha(ROSTER)) == report
    print("source", sha(ROSTER), counts, stages, report["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
