"""Independent address proof. Use full-prefix slices, never the producer cursor."""

from collections import Counter
import sys
from zipfile import ZipFile

from equisymbol.paired_stream import PairedStrip
from equisymbol.answer_runs.tape import BARRIER
from equisymbol.phrase_ink.alphabet import MAX_MARKS, MAX_WIDTH
from . import study as s, emit, course, camera
from .study import c


def windows(page, marks):
    if not marks:
        return []
    m = len(marks)
    return [[i, i + m] for i in range(len(page) - m + 1) if page[i : i + m] == marks]


def choices(page, at, room, abc):
    ok = {0}
    for start in at:
        for j in range(start + 1, min(start + MAX_WIDTH, start + room, len(page)) + 1):
            if page[j - 1] == BARRIER:
                break
            k = abc.indices.get(page[start:j])
            if k is not None:
                ok.add(k)
    return ok


def check(site, payload, answer, mode, tape, stats, counts):
    abc = tape.abc
    page = site[1].page
    snap = ()
    widths = []
    code = []
    assert answer["mode"] == mode
    trail = answer["decisions"]
    assert 0 < len(trail) <= MAX_MARKS + 1
    starts = range(len(page))
    for j, v in enumerate(trail):
        k = v["action"]
        assert v["start"] == len(snap) < MAX_MARKS and 0 <= k < abc.count
        assert 0 < v["probability"] <= 1 and 0 < v["free_probability"] <= 1
        assert k or j + 1 == len(trail)
        assert 0 <= v["retained"] <= 1 + 1e-10 and 0 <= v["free"] < abc.count
        room = MAX_MARKS - len(snap)
        assert len(abc.paths[v["free"]]) <= room and len(abc.paths[k]) <= room
        if mode == "page":
            allowed = choices(page, starts, room, abc)
            assert v["legal"] == len(allowed) and k in allowed
            assert (v["free"] in allowed) == (v["free"] == k)
            if k == v["free"]:
                assert (
                    abs(v["probability"] * v["retained"] - v["free_probability"])
                    < 1e-10
                )
            else:
                assert v["probability"] * v["retained"] <= v["free_probability"] + 1e-10
        else:
            assert v["matches"] is None and v["legal"] == counts[room]
            assert (
                k == v["free"]
                and v["probability"] == v["free_probability"]
                and v["retained"] == 1.0
            )
        if k:
            snap += abc.paths[k]
            widths.append(len(abc.paths[k]))
            code.append(k)
        assert v["end"] == len(snap)
        if mode == "page":
            hits = windows(page, snap)
            assert v["matches"] == len(hits) and (hits or not snap)
            starts = [span[1] for span in hits]
    matches = windows(page, snap)
    stats["sealed"] += 1
    stats["decisions"] += len(trail)
    stats["ink"] += len(snap)
    stats["constrained"] += sum(e["free"] != e["action"] for e in trail)
    assert answer["glyphs"] == len(snap)
    assert answer["matches"] == len(matches) and answer["interval"] == (
        matches[0] if matches else None
    )
    if not snap:
        assert (
            answer["packet"] is None
            and answer["status"] == "declined"
            and not answer["text"]
        )
        assert len(trail) == 1 and answer["stop"] == "eos"
    else:
        blob = payload(answer["packet"])
        assert tuple(tape.ink.reopen(blob)) == snap
        assert (
            tape.ink.display(blob) == answer["text"]
            and abc.recover(tape.ink, blob, widths) == code
        )
        assert (trail[-1]["action"] == 0) == (len(snap) < MAX_MARKS)
        assert answer["stop"] == ("limit" if len(snap) == MAX_MARKS else "eos")
        assert answer["status"] == ("limit" if len(snap) == MAX_MARKS else "answer")
        stats["written"] += 1
    if not matches:
        assert answer["quote"] is None and (mode == "free" or not snap)
    else:
        stats["citations"] += 1
        stats["ambiguous"] += len(matches) > 1
        base = PairedStrip.loads(site[2])
        quote = PairedStrip.loads(payload(answer["quote"]))
        a, b = matches[0]
        for src, q in ((base.reading, quote.reading), (base.original, quote.original)):
            assert q.cells == src.cells[a:b]
        assert quote.reading.cells == PairedStrip.loads(blob).reading.cells
        stats["source_cells"] += len(quote)


def prefix_check(free, page, totals):
    a, b = free["decisions"], page["decisions"]
    totals["pairs"] += 1
    if free["status"] == "declined":
        totals["refused_initially"] += 1
        assert page["status"] == "declined"
    if page["status"] == "declined" and free["status"] != "declined":
        totals["new_refusals"] += 1
    for j, (x, y) in enumerate(zip(a, b)):
        totals["histories"] += 1
        if x["action"] != y["free"]:
            totals["different_unrestricted_maxima"] += 1
            return
        if x["free_probability"] != y["free_probability"]:
            totals["different_probabilities"] += 1
        if x["action"] != y["action"]:
            totals["first_forced"] += 1
            totals["at_start"] += j == 0
            totals["later"] += j > 0
            totals["rejected_stop"] += y["action"] == 0
            totals["other_path_same_surface"] += page["packet"] == free["packet"]
            return
    assert (
        len(a) == len(b)
        and page["packet"] == free["packet"]
        and page["stop"] == free["stop"]
    )
    totals["identical"] += 1
    totals["identical_ordinary"] += free["status"] == "answer"


def main(pin):
    kernel = c.read(
        s.path("kernel"),
        "d20137a62d6a6c11f0b938b557a29e4c071ce85a1c285d103d3565662e8549a2",
    )
    assert kernel["count"] == 9
    c.verify({k: v["source"] for k, v in kernel["modules"].items()})
    pairs = {name: Counter() for name in ("frozen", "trained")}
    t, b = s.begin(
        "verification", *emit.CODE, s.R / "verify.py", c.check(s.path("outputs"), pin)
    )
    doc = s.read("outputs", pin)
    cam = s.read("camera", doc["camera"])
    tap = course.tapes()
    stats = {k: Counter() for k in emit.CONDITIONS}
    counts = Counter(map(len, tap.abc.paths))
    widths = {
        j: sum(v for k, v in counts.items() if k <= j) for j in range(1, MAX_MARKS + 1)
    }
    covered = set()
    checked = 0
    omitted = Counter()
    with ZipFile(s.file(doc, emit.FILES)) as store, ZipFile(
        s.file(cam, camera.INK)
    ) as ink:

        def payload(key):
            raw = store.read(key + ".eqr")
            assert c.digest(raw) == key
            covered.add(key)
            return raw

        seq = zip(
            camera.cases(),
            s.rows(cam, camera.SOURCES),
            emit.units(cam, tap),
            s.rows(doc, emit.BOOK),
            strict=True,
        )
        for i, ((case, p, q), source, site, line) in enumerate(seq):
            assert (
                case == source["case"] == line["case"]
                and site[0] == source
                and source["index"] == i
            )
            assert all(line[k] == v for k, v in source.items())
            for key, x in (("p", p), ("q", q)):
                if x is not None:
                    assert case[key] == c.digest(x)
            for k in ("page", "question"):
                if source[k]:
                    assert c.digest(ink.read(source[k] + ".eqr")) == source[k]
            if line["missing"]:
                assert line["missing"] == ("input" if not site[1] else "width")
                assert not line["arms"] and (not site[1] or not site[1].within)
                omitted[line["missing"]] += 1
                continue
            checked += 1
            assert site[1].within and line["positions"] == len(site[1].line)
            assert set(line["arms"]) == set(emit.CONDITIONS)
            for k in emit.CONDITIONS:
                check(
                    site,
                    payload,
                    line["arms"][k],
                    k.split("_")[1],
                    tap,
                    stats[k],
                    widths,
                )
            for name, v in pairs.items():
                prefix_check(
                    line["arms"][name + "_free"], line["arms"][name + "_page"], v
                )
            if not (i + 1) % 250:
                print("checked", i + 1, checked, len(covered), flush=True)
        assert len(covered) == len(store.infolist()) == doc["packets"]
    assert (
        i + 1 == doc["inputs"] == 1910
        and doc["issued"] == checked
        and dict(omitted) == doc["excluded"]
    )
    for k, v in stats.items():
        old = doc["measures"][k]
        for x, y in (
            ("sealed", "issued"),
            ("decisions", "steps"),
            ("ink", "marks"),
            ("citations", "located"),
            ("constrained", "constrained"),
            ("ambiguous", "ambiguous"),
        ):
            assert v[x] == old[y]
    print(checked, stats["trained_page"], flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        camera=doc["camera"],
        fit=doc["fit"],
        attempts=i + 1,
        kernel="d20137a62d6a6c11f0b938b557a29e4c071ce85a1c285d103d3565662e8549a2",
        paths={k: dict(v) for k, v in pairs.items()},
        issued=checked,
        omitted=dict(omitted),
        unique=len(covered),
        totals={k: dict(v) for k, v in stats.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
