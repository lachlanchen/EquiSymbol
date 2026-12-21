"""Guarded reference join, exact withdrawal test and matched coverage comparison."""

import sys
import numpy as np
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
from pathlib import Path
from equisymbol.visual_dialogue import visible_subject as v, ink
from research.pictured_catalogue import assess as original
from . import audit, sources, study as s
from .study import c

DRAWS = 10000
KEYS = (
    "present_name",
    "present_answers",
    "missing_name",
    "missing_named_decline",
    "missing_illustrations",
    "both_languages",
    "all_missing",
    "perfect",
)


class Withdrawn:
    """Shadow edition with precisely one lookup removed. It never changes another entry."""

    def __init__(self, book, name):
        self.book = book
        self.name = name
        self.calls = []

    def lookup(self, name):
        self.calls.append(name)
        return None if name == self.name else self.book.lookup(name)

    def picture(self, item):
        return self.book.picture(item)


def remove(book, omitted, page):
    chosen = page["name"]
    shelf = Withdrawn(book, omitted)
    table, status = v.entry(shelf, v.title_stream(chosen))
    if chosen is None:
        assert not shelf.calls and status == page["status"] == "unreadable"
        return "none"
    assert shelf.calls == [chosen]
    if chosen == omitted:
        if table is not None or status != "missing":
            return "substituted"
        return "withdrawn" if page["status"] == "opened" else "none"
    if status != page["status"]:
        return "substituted"
    if table is None:
        assert page["reply"] is None
        return "none"
    assert ink.visual_hash(table.render()[0]) == page["reply"]["sheet"]
    # Check both the entry's complete visible layout and each selected address.
    assert [table.rows[i - 1].ink.digest for i in page["reply"]["rows"]] == page[
        "reply"
    ]["marks"]
    return "retained"


def scores(ref, row, book, expected):
    truth = ref["title"]
    target = list(reversed(expected)) if ref["reverse"] else expected
    table = {page["name"]: page for page in row["pages"]}
    changes = {}
    outputs = {}
    event = row["direction"]["reverse"] == ref["reverse"]
    for mode, decision in row["arms"].items():
        name = decision["name"]
        page = table[name]
        sequence = page["reply"]
        exact_name = name == truth
        offered = sequence is not None
        assert offered == (page["status"] == "opened")
        shows = offered and bool(sequence["marks"])
        if exact_name:
            if ref["present"]:
                assert offered and sequence["sheet"] == ref["captioned"]
            else:
                assert not offered and page["status"] == "missing"
        complete = bool(
            ref["present"]
            and exact_name
            and shows
            and sequence["stop"] == "stop"
            and sequence["marks"] == target
        )
        if ref["present"] and mode != "closed" and name not in changes:
            changes[name] = remove(book, truth, page)
        outputs[mode] = dict(
            name=exact_name,
            direction=event,
            complete=complete,
            opening=offered,
            illustrated=shows,
            wrong_page=shows and not exact_name,
            named_decline=exact_name and page["status"] == "missing",
            status=page["status"],
            route=decision["source"],
            decline=name is None,
            selected=page["packet"],
            written=sequence["payload"] if offered else None,
            withdrawal=changes[name] if mode != "closed" and ref["present"] else None,
        )
    result = {
        k: ref[k]
        for k in ("ordinal", "form", "present", "language", "reverse", "id", "serif")
    }
    return result | dict(grades=outputs)


def join(verification):
    check, bound = s.load("verified", verification)
    release, _ = s.load("answers", check["answers"])
    source, _ = s.load("sources", release["source"])
    assert (
        check["checked"]["cases"] == release["total"] == 8 * source["pairs"]
        and source["qualified"]
    )
    output, _, _ = audit.files(release)
    inputs, archive = s.inputs(source)
    assert len(inputs) == release["total"] and archive.exists()
    # Only now access references.
    refs = list(
        c.consume(
            s.FRAMES / "references.jsonl.gz", source["files"]["references.jsonl.gz"]
        )
    )
    rows = {x["id"]: x for x in c.consume(output, release["files"][output.name])}
    assert len(rows) == len(refs) and {x["id"] for x in refs} == set(rows)
    bound.update(c.pins([s.R / "assess.py", "research/pictured_catalogue/assess.py"]))
    cache = {}
    results = []
    with v.volume.library() as book:
        cover = set(v.m.titles(book))
        for j, r in enumerate(refs):
            q = rows[r["id"]]
            key = r["title"]
            assert r["present"] == (key in cover)
            assert r["form"] == r["ordinal"] % 16 and (
                r["serif"],
                r["damage"],
            ) == sources.style(r["ordinal"], r["language"], r["reverse"])
            assert (
                ink.visual_hash(
                    ink.snapshot(r["wording"], serif=r["serif"], damage=r["damage"])
                )
                == q["rgb"]
            )
            if key not in cache:
                cache[key] = original.reference(r, book) if r["present"] else []
            results.append(scores(r, q, book, cache[key]))
            if j % 128 == 127:
                print("compared", j + 1, flush=True)
    assert len(cache) == 2 * source["pairs"]
    return bound, results


def pairs(rows):
    organized = defaultdict(list)
    for r in rows:
        organized[r["ordinal"]].append(r)
    packed = []
    for k in range(len(organized)):
        group = organized[k]
        assert len(group) == 8 and {
            (x["present"], x["language"], x["reverse"]) for x in group
        } == {
            (a, b, c)
            for a in [True, False]
            for b in ["en", "zh"]
            for c in [True, False]
        }
        assert all(x["form"] == k % 16 for x in group)
        values = {}
        for mode in s.PROBES:
            yes = [x["grades"][mode] for x in group if x["present"]]
            no = [x["grades"][mode] for x in group if not x["present"]]
            available = sum(y["complete"] for y in yes)
            correct = sum(y["named_decline"] for y in no)
            v = (
                sum(y["name"] for y in yes) / 4,
                available / 4,
                sum(y["name"] for y in no) / 4,
                correct / 4,
                sum(y["illustrated"] for y in no) / 4,
                int(available == 4),
                int(correct == 4),
                int(available == 4 and correct == 4),
            )
            values[mode] = dict(zip(KEYS, v, strict=True))
        packed.append(dict(ordinal=k, form=k % 16, values=values))
    return packed


def effects(packed, clusters, reps=DRAWS):
    a = np.array(
        [[[p["values"][j][k] for k in KEYS] for j in s.PROBES] for p in packed], float
    )
    labels = np.asarray([p[clusters] for p in packed])
    groups = np.unique(labels)
    matrix = np.array([a[labels == i].mean(0) for i in groups])
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    index = rng.integers(len(groups), size=(reps, len(groups)))
    count = np.stack([np.bincount(t, minlength=len(groups)) for t in index])
    sampled = (count @ matrix.reshape(len(groups), -1) / len(groups)).reshape(
        reps, len(s.PROBES), len(KEYS)
    )
    centre = matrix.mean(0)
    joint = s.PROBES.index("joint")
    result = {}
    for j, method in enumerate(s.PROBES):
        metrics = {}
        for k, score in enumerate(KEYS):
            intervals = np.quantile(sampled[:, j, k], [0.025, 0.975]).tolist()
            ci = np.quantile(
                sampled[:, joint, k] - sampled[:, j, k], [0.025, 0.975]
            ).tolist()
            delta = matrix[:, joint, k] - matrix[:, j, k]
            metrics[score] = dict(
                rate=float(centre[j, k]),
                interval=intervals,
                joint_minus=float(centre[joint, k] - centre[j, k]),
                contrast=ci,
                gains=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
            )
        result[method] = metrics
    return dict(groups=len(groups), arms=result)


def group(rows):
    measures = (
        "name",
        "direction",
        "complete",
        "opening",
        "illustrated",
        "wrong_page",
        "named_decline",
        "decline",
    )
    result = {}
    for selector in s.PROBES:
        a = [x["grades"][selector] for x in rows]
        b = [x["grades"]["joint"] for x in rows]
        result[selector] = dict(
            **{k: sum(y[k] for y in a) for k in measures},
            status=Counter(x["status"] for x in a),
            route=Counter(x["route"] for x in a),
            gains={
                k: sum(y[k] and not x[k] for x, y in zip(a, b, strict=True))
                for k in measures
            },
            losses={
                k: sum(x[k] and not y[k] for x, y in zip(a, b, strict=True))
                for k in measures
            },
            withdrawal=Counter(
                x["withdrawal"] for x in a if x["withdrawal"] is not None
            ),
        )
    return dict(n=len(rows), arms=result)


def summarize(rows, reps=DRAWS):
    paired = pairs(rows)
    main = effects(paired, "ordinal", reps)
    by_frame = effects(paired, "form", reps)
    sets = {}
    for flag, tag in ((True, "present"), (False, "missing")):
        allowed = [r for r in rows if r["present"] == flag]
        sets[tag] = {"all": group(allowed)}
        for lang in ("en", "zh"):
            sets[tag][lang] = group([r for r in allowed if r["language"] == lang])
        for face in (0, 1):
            sets[tag][f"serif_{face}"] = group(
                [r for r in allowed if int(r["serif"]) == face]
            )
    a = main["arms"]
    candidate = a["joint"]
    discarded = sets["present"]["all"]["arms"]["joint"]["withdrawal"]
    assert set(discarded) <= {"none", "withdrawn", "retained", "substituted"} and sum(
        discarded.values()
    ) == 4 * len(paired)
    gate = dict(
        complete=candidate["present_answers"]["rate"] >= 0.75,
        improved=a["closed"]["present_answers"]["contrast"][0] > 0,
        spuriosity=candidate["missing_illustrations"]["rate"] <= 0.05,
        named=candidate["missing_name"]["rate"] >= 0.75,
        substitution=discarded["substituted"] == 0,
    )
    ok = all(gate.values())
    return paired, dict(
        pairs=len(paired),
        questions=len(rows),
        strata=sets,
        paired=main,
        wording=by_frame,
        criteria=gate,
        recommendation=ok,
        beats_previous=a["previous"]["perfect"]["contrast"][0] > 0,
        draws=reps,
    )


def main(pin):
    t = s.begin("result")
    if s.POST.exists():
        raise FileExistsError(s.POST)
    bound, rows = join(pin)
    paired, result = summarize(rows)
    with TemporaryDirectory(dir=s.W) as tmp:
        base = Path(tmp)
        files = {
            f + ".jsonl.gz": c.rows(base / (f + ".jsonl.gz"), data)
            for f, data in (("grades", rows), ("pairs", paired))
        }
        base.rename(s.POST)
    s.publish("result", t, bound, verification=pin, files=files, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
