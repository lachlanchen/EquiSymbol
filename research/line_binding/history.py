"""Replay earlier optical outputs without resegmentation, and two-candidate references.

CPU. Cache exactly repeated unlabeled tapes and feature vectors by lossless ink
fingerprint. A separate pass below checks the original uncached method.
"""

from collections import Counter, defaultdict
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
import torch

from radial.stream_deictic import picture
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon
from research import stream_referents as competing
from research.stream_shelf import reader
from research.stream_referent_pairs import fetch
from research.emit_stream_inline import cpu, receipt
from research.line_context import audit, collect, compare, recount
from research.line_eye import measures, run
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from . import measure, score
from .questions import PRIVATE, PUBLIC

EARLY = "f99525c26dd386b179bc73bf520f832e791f2dbecf7ebdac7ab69c713883e8c6"
CHECK = "5f1b27a5985f1f371c7eafe3ab25ce7277a8168b364b4959f913fc4bf28c83ee"
PAIRS = "7c407dd9ac6d04df3eae3a72d5a9c0c663952f41af2552dd2befb49dbf9c3d7b"
OBS = PRIVATE / "reused.jsonl.gz"
RESULT = PUBLIC / "reused.json"
NAMES = measure.ALL


class Cache:
    def __init__(self, bound):
        self.models = measure.load(bound)
        self.features = {}
        self.streams = {}
        self.stats = Counter()
        self.timed = set()

    @torch.inference_mode()
    def __call__(self, foil, source):
        key = foil.fingerprint
        n = len(foil)
        self.stats["requests"] += 1
        assert all(g.text is None for g in foil.cells)
        if not 0 < n <= measure.LIMIT:
            self.stats["outside"] += 1
            return {}
        if key not in self.streams:
            stack = []
            for g in foil.cells:
                h = g.digest
                if h not in self.features:
                    self.features[h] = picture(g)
                stack.append(self.features[h])
            x = torch.from_numpy(np.stack(stack))[None]
            lengths = torch.tensor([n, n])
            choices = {}
            for m, model in self.models.items():
                t = model.net(x, lengths[:1], lengths[1:])[0].flatten()
                p = t.softmax(0)
                assert torch.isfinite(p).all()
                i, j = divmod(int(t.argmax()), n)
                mass = p.topk(min(2, n * n)).values.tolist() + [0.0]
                choices[m] = dict(
                    field="question",
                    begin=i,
                    end=j + 1,
                    pixels=Folio(foil.cells[i : j + 1]).fingerprint,
                    probability=mass[0],
                    next_probability=mass[1],
                )
                self.stats["network_calls"] += 1
            self.streams[key] = choices
        choice = self.streams[key]
        if source not in self.timed:
            self.timed.add(source)
            original = measure.record(foil, self.models)
            assert original["replies"] == choice
            self.stats["checked_uncached"] += len(choice)
        return choice


def competing_source():
    assert sha(competing.RESERVE) == PAIRS and __debug__
    record = read(competing.RESERVE)
    for path, field in (
        (competing.ANSWERS, "answers"),
        (competing.SOURCE, "sources"),
        (competing.EXCLUSIONS, "exclusions"),
    ):
        assert sha(path) == record[field]
    gold = read(competing.ANSWERS)
    source = read(competing.SOURCE)
    assert len(source["questions"]) == 3584
    spell = lexicon().alphabet.spelling.render
    with reader() as book:
        for i, ((q, target), text, expected, case) in enumerate(
            zip(
                competing.questions(gold["entries"]),
                source["questions"],
                gold["keys"],
                record["cases"],
                strict=True,
            )
        ):
            assert text["id"] == i == case["id"] and text["pieces"] == q["pieces"]
            assert expected == target and case["digest"] == competing.h(repr(q["pieces"]))
            assert all(q[k] == case[k] for k in ("task", "pair", "z"))
            if q["task"] not in ("name", "ink"):
                continue
            cells = []
            points = []
            for part in q["pieces"]:
                points.append(len(cells))
                if isinstance(part, str):
                    cells.extend(spell(part.encode()).cells)
                else:
                    item = source["pictures"][part]
                    g = fetch(book, item)
                    assert item["digest"] == g.digest and g.text is None
                    cells.append(g)
            assert len(points) == 5 and points[2] == points[1] + 1 and points[4] == points[3] + 1
            assert cells[points[1]].digest != cells[points[3]].digest
            dest = points[1 + 2 * q["referent"]]
            yield i, q, Folio(tuple(cells)).strip_labels(), dest, points[1::2]


def earlier_source():
    assert sha(compare.REPORT) == EARLY and sha(recount.DEST) == CHECK
    report = read(compare.REPORT)
    assert read(recount.DEST)["input"] == EARLY
    manifest, base, second, _ = audit.setups(report["freeze"], report["control"])
    grades = load_rows(compare.GRADES, report["grades"])
    alphabet = score.register()
    assert tuple(bytes.fromhex(g.digest) for g in alphabet) == base.symbols
    for src, grade, *reads in zip(
        collect.roster("repeat"),
        grades,
        *(collect.records(manifest, m) for m in measure.STYLES),
        strict=True,
    ):
        c, i, f, png, data = src
        if c == "paragraph":
            continue
        sig = run.signature(c, i, f, png)
        assert sha256(data).hexdigest() == png and all(
            all(r[k] == v for k, v in sig.items()) for r in (grade, *reads)
        )
        a = second if c == collect.MORE else base
        meta, t, title, _ = a.answer(c, i, f, png)
        x = a.layer.stream(t).blind().visual.strip_labels()
        ordered = a.forms(t)
        assert title in ordered and measures.digest(ordered) == x.fingerprint
        position = ordered.index(title)
        group = meta["language"] + "_" + f
        if c != "earlier":
            group = meta["split"] + "_" + group
        group = c + "/" + group
        yield sig, group, "typed", x, x, position, None
        page = run.photo(data)
        for m, r in zip(measure.STYLES, reads, strict=True):
            boxes = [b for _, cells in r.get("rectangles", []) for b in cells]
            y = []
            for letter, b in zip(r.get("letters", []), boxes, strict=True):
                k = letter[10]
                assert k is None or 0 <= k < len(alphabet)
                y.append(Glyph.from_image(page.crop(b)) if k is None else alphabet[k])
            obs = Folio(tuple(y)).strip_labels()
            orig = r.get("working", {})
            codes = [bytes.fromhex(g.digest) for g in y]
            if codes:
                assert obs.fingerprint == orig["ink"]
            span = measures.title(orig["reference"], codes) if orig.get("status") == "ok" else None
            assert bool(span) == (0 < len(obs) <= measure.LIMIT)
            ref = grade["answers"][m]["working"]
            assert ref["title"] == (span is not None and codes[slice(*span)] == [title])
            assert ref["visible"] == (title in codes)
            yield sig, group, m, x, obs, position, span


def generate(cache, totals):
    states = Counter()
    disagreement = Counter()
    for sig, group, m, x, y, i, prior in earlier_source():
        choices = cache(y, (group, m))
        old = choices.get("parent")
        baseline = None if not old else (old["begin"], old["end"])
        if m != "typed" and prior != baseline:
            disagreement[m] += 1
        scores = score.metrics(
            [g.digest for g in x.cells], [g.digest for g in y.cells], i, i + 1, choices
        )
        if sum(g.digest == x.cells[i].digest for g in x.cells) > 1:
            for val in scores.values():
                val.pop("placed", None)
                val.pop("includes", None)
                val["nonunique"] = 1
        states[m] += 1
        yield {
            **sig,
            "group": group,
            "eye": m,
            "source": y.fingerprint,
            "title": x.cells[i].digest,
            "index_x": i,
            "prior": prior,
            "replies": choices,
            "scores": scores,
        }
        if m == "context" and states[m] % 1024 == 0:
            print("past", states[m], cache.stats, flush=True)
    assert states == {k: 6144 for k in ("typed", "predict", "context")}
    for j, q, page, i, sites in competing_source():
        name = q["task"]
        group = f"marks/{name}_" + ("zh" if q["z"] else "en")
        choices = cache(page, (group, "marks"))
        assert set(choices) == set(NAMES)
        scores = {}
        for m, v in choices.items():
            exact = v["begin"] == i and v["end"] == i + 1
            assert exact == (v["pixels"] == Folio((page.cells[i],)).fingerprint)
            scores[m] = dict(
                calls=1,
                matched=int(exact),
                other=int(v["begin"] == sites[1 - q["referent"]] and v["end"] == v["begin"] + 1),
            )
        yield dict(
            index=j,
            pair=q["pair"],
            group=group,
            sites=sites,
            index_x=i,
            title=page.cells[i].digest,
            eye="marks",
            source=page.fingerprint,
            replies=choices,
            scores=scores,
        )
        states[name] += 1
    assert states["name"] == states["ink"] == 1024
    totals.update(
        views=dict(states),
        vs_archive=dict(disagreement),
        feature_keys=len(cache.features),
        unique=len(cache.streams),
        cache=dict(cache.stats),
    )


def summarize(rows):
    data = defaultdict(lambda: defaultdict(lambda: {m: Counter() for m in NAMES}))
    for v in rows:
        for g in ("all", v["group"]):
            stats = data[v["eye"]][g]
            for m in NAMES:
                stats[m].update(v["scores"][m])
    counts = {
        e: {
            g: score.summaries(r) if e != "marks" else {m: dict(v) for m, v in r.items()}
            for g, r in groups.items()
        }
        for e, groups in data.items()
    }
    assert set(counts) == {"typed", "marks", "predict", "context"} and len(counts["marks"]) == 5
    for e, d in counts.items():
        assert all(v["calls"] == (2048 if e == "marks" else 6144) for v in d["all"].values())
        if e != "marks":
            assert len(d) == 21
    old = counts["predict"]
    focus = "second/test_zh_mono"
    z = old[focus]
    others = {
        g: score.drop_ok(d)
        for g, d in old.items()
        if g != focus and ("/test_" in g or g.startswith("earlier/"))
    }
    assert len(others) == 11 and z["parent"]["calls"] == 256
    a, b = z["parent"]["matched"], z["transport"]["matched"]
    checks = dict(
        minimum=b >= 192,
        relative=b >= a + 40,
        groups=all(others.values()),
        typed=score.drop_ok(counts["typed"]["all"]),
        deictic=score.drop_ok(counts["marks"]["all"]),
    )
    return dict(counts=counts, tests=checks, group_tests=others, retained=all(checks.values()))


def main(pin):
    start = perf_counter()
    root = cpu()
    if OBS.exists() or RESULT.exists():
        raise FileExistsError("Preserve historical replay")
    manifest = measure.closure(pin)
    totals = {}
    sums = save_rows(OBS, generate(Cache(manifest["bindings"]), totals))
    results = summarize(load_rows(OBS, sums))
    bindings = dict(
        source=EARLY,
        check=CHECK,
        other=PAIRS,
        fresh=pin,
        cache=sha(__file__),
        score=sha(score.__file__),
        measure=sha(measure.__file__),
        pairs=sha(competing.__file__),
    )
    assert sha(measure.FRESH) == pin
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] <= 2700
    write(RESULT, dict(bindings=bindings, resource=cost, rows=sums, summary=totals, **results))
    print("terminal", sha(RESULT), results["tests"], totals, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
