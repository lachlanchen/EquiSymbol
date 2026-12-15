"""Independent direct CPU replay, exact pixel checks and paired question bootstrap."""

from collections import Counter, defaultdict
from html import unescape
from time import perf_counter
import sys
import numpy as np

from radial.ilm.tokens import lexicon
from radial.ilm.paper import photo, BookInput
from radial.stream_folio import Glyph, Folio
from equisymbol.optics import press
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from . import panel, measure, photograph, score, train
from .questions import PUBLIC, PRIVATE

RESULT = PUBLIC / "cpu.json"
ARCHIVE = PRIVATE / "cpu.jsonl.gz"
ARMS = ("parent", "clean", "guide", "damage", "transport")
STRATA = ("han", "compound", "english")


def originals():
    seal = read(panel.DESIGN)
    assert sha(panel.DESIGN) == train.TITLES and sha(panel.CLAIMS) == seal["private"]
    cases = {(p["site"], p["id"]): p for p in seal["cases"]}
    table = {}
    for site, item, _, _ in panel.queries(seal["wire"]):
        k = site, item["question_id"]
        if k not in cases:
            continue
        p = cases[k]
        t = unescape(item["title"])
        assert p["question"] == panel.h(t)
        chars = lexicon().alphabet.spelling
        # Rasterize one Unicode character per call rather than using the full string path.
        seq = Folio(tuple(chars.cell(c) for c in t)).strip_labels()
        assert seq.fingerprint == p["ink"]
        if site == "chinese":
            positions = [i for i, c in enumerate(t) if panel.UNIT.fullmatch(c)]
            a, b = positions[0], positions[-1] + 1
            group = "han" if a + 1 == b else "compound"
        else:
            first, last = [i for i, c in enumerate(t) if c in '"“”']
            a, b, group = first + 1, last, "english"
        assert group == p["group"] and panel.h(t[a:b]) == p["target"]
        aim = Folio(seq.cells[a:b])
        assert aim.fingerprint == p["answer"]
        table[p["rank"]] = group, seq, aim
    assert len(table) == 384
    return table


def views(templates, records):
    for name, (_, foil, _) in sorted(templates.items()):
        yield (name, "typed", "typed"), foil, foil.fingerprint
    bank = BookInput("trained").stream(" ").cells + press().cells
    for mark, png in photograph.pages(train.IMAGES):
        image = photo(png)
        for which in ("predict", "context"):
            key = mark["rank"], which, mark["face"]
            y = []
            obs = records[key]["observation"]
            for b, s in zip(obs.get("boxes", ()), obs.get("slots", ()), strict=True):
                glyph = Glyph.from_image(image.crop(tuple(b))) if s is None else bank[s]
                y.append(glyph)
            yield key, Folio(tuple(y)).strip_labels(), mark["png"]


def rowkey(r):
    return r["rank"], r["eye"], r["face"]


def countercheck(pin, graded, totals, observations):
    templates = originals()
    records = {rowkey(v): v for v in measure.rows(pin)}
    grades = {rowkey(v): v for v in load_rows(score.PER_ROW, graded["grades"])}
    assert len(records) == 1920 and set(records) == set(grades)
    spec = read(measure.FRESH)["bindings"]
    t = perf_counter()
    models = measure.load(spec, "cpu")
    times = {m: [] for m in ARMS}
    totals["restore_all"] = perf_counter() - t
    matches = Counter()
    status = Counter()
    maximum = dict.fromkeys(ARMS, 0.0)
    for idx, (key, foil, source) in enumerate(views(templates, records)):
        rank, eye, face = key
        group, x, target = templates[rank]
        record = records.pop(key)
        grade = grades.pop(key)
        assert source == record["source"] == grade["source"] and group == grade["group"]
        assert [g.digest for g in foil.cells] == record["cells"]
        assert record["state"] == ("ok" if 1 <= len(foil) <= 256 else "outside")
        visible = any(
            tuple(g.digest for g in foil.cells[j : j + len(target)])
            == tuple(g.digest for g in target.cells)
            for j in range(len(foil) - len(target) + 1)
        )
        samples = {}
        scores = []
        for j in range(5):
            m = ARMS[(idx + j) % len(ARMS)]
            g = grade["scores"][m]
            assert g["visible"] == visible and g["full"] == (foil.fingerprint == x.fingerprint)
            if record["state"] == "ok":
                status[m] += 1
                t = perf_counter()
                guess = models[m].select(foil)
                elapsed = perf_counter() - t
                times[m].append(elapsed)
                gpu = record["replies"][m]
                assert Folio(foil.cells[gpu["begin"] : gpu["end"]]).fingerprint == gpu["pixels"]
                correct = gpu["pixels"] == target.fingerprint
                length = gpu["end"] - gpu["begin"]
                assert g["over"] == (length > len(target)) and g["short"] == (length < len(target))
                reply = guess.receipt()
                same = all(reply[k] == gpu[k] for k in ("begin", "end", "field", "pixels"))
                maximum[m] = max(
                    maximum[m], *(abs(reply[k] - gpu[k]) for k in ("probability", "next_probability"))
                )
                matches[m] += int(same)
                samples[m] = dict(reply=reply, same=same, seconds=elapsed)
            else:
                assert not record["replies"] and not g["valid"]
                correct = False
            assert g["matched"] == correct
            scores.append((m, int(correct)))
        observations[(group, *key)] = [dict(scores)[m] for m in ARMS]
        yield dict(rank=rank, eye=eye, face=face, source=source, results=samples)
        if (idx + 1) % 384 == 0:
            print("unmodified CPU", idx + 1, "replayed", flush=True)
    assert not grades and not records and len(observations) == 1920
    totals["checks"] = {
        m: dict(
            calls=status[m],
            identical=matches[m],
            probability_delta=maximum[m],
            seconds=sum(times[m]),
            median=float(np.median(times[m])),
            p90=float(np.percentile(times[m], 90)),
        )
        for m in ARMS
    }
    totals["same"] = all(status[m] == matches[m] > 0 for m in ARMS)


def paired(obs, expected):
    checked = 0
    maxerr = 0.0
    # Count multiplicities in each bootstrap bag. All paired contrasts share the same draws.
    for eye in ("typed", "predict", "context"):
        groups = {}
        for group in STRATA:
            rows = defaultdict(list)
            for (g, k, m, f), vector in obs.items():
                if g == group and eye == m:
                    rows[k].append(vector)
            assert len(rows) == 128 and {len(v) for v in rows.values()} == (
                {1} if eye == "typed" else {2}
            )
            a = np.array([rows[k] for k in sorted(rows)], np.float64)
            groups[group] = a.mean(1)
            for m, v in zip(ARMS, a.sum((0, 1)), strict=True):
                assert v == expected["counts"][eye][group]["both"][m]["matched"]
        for g in ("all", *STRATA):
            x = np.stack((list(groups.values()) if g == "all" else [groups[g]]))
            samples = np.random.default_rng(8125320).integers(128, size=(len(x), 10000, 128))
            mult = np.zeros((len(x), 10000, 128), dtype=np.int32)
            np.add.at(
                mult, (np.arange(len(x))[:, None, None], np.arange(10000)[None, :, None], samples), 1
            )
            assert np.all(mult.sum(-1) == 128)
            parent, clean, guide, damage, transport = x.transpose(2, 0, 1)
            for effect, z in dict(
                transport_parent=transport - parent,
                guide_clean=guide - clean,
                damage_clean=damage - clean,
                transport_damage=transport - damage,
                interaction=(transport - damage) - (guide - clean),
            ).items():
                r = expected["intervals"][eye][g][effect]
                assert (
                    r["positive"] == (z > 0).sum()
                    and r["negative"] == (z < 0).sum()
                    and r["equal"] == (z == 0).sum()
                )
                b = np.einsum("abc,ac->b", mult, z) / z.size
                ci = np.percentile(b, [2.5, 97.5])
                maxerr = max(maxerr, abs(float(z.mean()) - r["delta"]), float(max(abs(ci - r["ci"]))))
                checked += 1
    assert maxerr < 1e-12 and checked == 60
    return dict(max_error=maxerr, intervals=checked)


def main(pin, grade_pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or sha(score.RESULT) != grade_pin or ARCHIVE.exists() or RESULT.exists():
        raise ValueError("Final uncached replay requires immutable source and grade hashes")
    graded = read(score.RESULT)
    assert graded["freeze"] == pin and graded["implementation"]["grading"] == sha(score.__file__)
    stats = {}
    obs = {}
    rows = save_rows(ARCHIVE, countercheck(pin, graded, stats, obs))
    ci = paired(obs, graded)
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] <= 2700
    write(
        RESULT,
        dict(
            freeze=pin,
            grades=grade_pin,
            rows=rows,
            code=sha(__file__),
            stats=stats,
            bootstrap=ci,
            resource=cost,
        ),
    )
    print("terminal", sha(RESULT), stats["same"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
