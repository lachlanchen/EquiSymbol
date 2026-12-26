"""Read public addresses again from the original CSV. Recount every packet."""

from collections import Counter, defaultdict
import csv
import io
import sys
import unicodedata
from zipfile import ZipFile

import numpy as np
from research.ink_prediction import emit
from research.visual_dialogue import common as c
from . import study as s, project, write, grade
from research.page_rhythm import select
from equisymbol.visual_dialogue import ink


def accepted(text, ending):
    z = unicodedata.normalize("NFKC", text or "").strip().upper()
    return "ABCD".index(z) if z in list("ABCD") and ending in c.STOP else -1


def count(table, cache, report, expected):
    with ZipFile(c.check(s.ORIGINAL, s.SHA)) as z:
        raw = {}
        for sub in s.SUBJECTS:
            with z.open("test/" + sub + ".csv") as fd:
                for i, r in enumerate(
                    csv.DictReader(
                        io.TextIOWrapper(fd, encoding="utf-8-sig", newline="")
                    )
                ):
                    raw[sub, i] = r
    answers = {}
    for part in report["parts"]:
        root = write.directory(part["first"])
        packets = c.check(root / emit.PACKETS, part["files"][emit.PACKETS])
        with ZipFile(packets) as archive:
            for row in c.consume(root / emit.ITEMS, part["files"][emit.ITEMS]):
                k = row["row"], row["view"]
                assert k not in answers and row["id"] == cache.turns[k[0]]["id"]
                assert c.digest(archive.read(row["packet"] + ".eqg")) == row["packet"]
                a = row["record"]
                answers[k] = (accepted(a["text"], a["stop"]), a["stop"], row["packet"])
    grouped = defaultdict(list)
    summary = defaultdict(Counter)
    pos = Counter()
    rotated = Counter()
    eye = project.model(table)
    n = 0
    for i, r in enumerate(c.consume(s.PLANS, table["plans"])):
        sub = r["subject"]
        original = raw[sub, r["index"]]
        assert (
            original["Question"] == r["stem"]
            and [original[k] for k in "ABCD"] == r["options"]
        )
        target = "ABCD".index(original["Answer"])
        pair = Counter()
        for j in (0, 1):
            index = i * 2 + j
            truth = 3 - target if j else target
            rec = expected[index]
            t = cache.turns[index]
            assert (
                t["source"] == r["id"] == rec["question"]
                and j == rec["reverse"] == t["reverse"]
            )
            items = [("text/raw", "text")]
            for name in s.FACES:
                info = t["views"][name]
                flag = info["decision"]["margin"] > 0
                actual = select.image(select.content(r, j), name)
                moved, recipe, info2 = eye.read(actual)
                assert (
                    info2 == info["decision"]
                    and info["paths"]["automatic"] in t["variants"]
                )
                assert (
                    ink.visual_hash(moved)
                    == t["variants"][info["paths"]["automatic"]]["planes"][0]["rgb"]
                )
                assert (
                    recipe.recover(moved) if recipe else moved
                ).tobytes() == actual.tobytes()
                pos[name] += int(flag)
                rotated[name] += int(info["rotated"] > 0)
                basic = name + "/raw"
                always = (
                    name + "/forced" if name + "/forced" in t["variants"] else basic
                )
                items.extend(
                    [
                        (name + "/raw", basic),
                        (name + "/forced", always),
                        (name + "/automatic", always if flag else basic),
                        (
                            name + "/ridge",
                            always if info["prior"]["margin"] > 0 else basic,
                        ),
                    ]
                )
            for k, variant in items:
                letter, ending, digest = answers[index, variant]
                result = rec["answers"][variant]
                assert result["packet"] == digest and result["letter"] == letter
                correct = int(letter == truth)
                assert correct == result["correct"]
                pair[k] += correct
                positions = len(t["variants"][variant]["ids"])
                for by in ("total", sub):
                    bucket = summary[by, k]
                    bucket.update(
                        answers=1,
                        positions=positions,
                        closed=int(ending in c.STOP),
                        valid=int(letter >= 0),
                        correct=correct,
                        cap=int(ending == "cap"),
                    )
                    bucket[("forward", "reverse")[j]] += correct
                n += 1
        z = {k: int(hit == 2) for k, hit in pair.items()}
        for key, val in z.items():
            for by in ("total", sub):
                summary[by, key].update(pairs=val, questions=1)
        for action in s.VARIANTS:
            z["grids/" + action] = (z["square/" + action] + z["jpeg/" + action]) * 0.5
        grouped[sub].append(z)
    assert n == table["n"] * 26 and len(answers) == sum(
        len(t["variants"]) for t in cache.turns
    )
    return (
        grouped,
        {k: dict(v) for k, v in summary.items()},
        pos,
        rotated,
        len(answers),
        n,
    )


def main(pin):
    t = s.begin("recount")
    result = s.read("result", pin)
    closed = s.read("sealed", result["sealed"])
    data = s.read("data", closed["inputs"])
    table = s.read("selection", data["selection"])
    native = s.read("write", closed["write"])
    with project.Cache(data) as cache:
        grades = list(c.consume(grade.GRADES, result["ledger"]))
        groups, reported, pos, rotated, n, logical = count(
            table, cache, native["report"], grades
        )
    for (sub, key), summary in reported.items():
        assert (
            summary
            == (result["totals"] if sub == "total" else result["subjects"][sub])[key]
        )
    for name in s.FACES:
        assert pos[name] == result["views"][name]["positive"]
        assert rotated[name] == result["views"][name]["rotated"]
    rng = np.random.default_rng(1261230)
    boot = defaultdict(lambda: np.zeros(10000))
    observed = Counter()
    for sub in s.SUBJECTS:
        by = groups[sub]
        size = len(by)
        draw = rng.integers(0, size, (10000, size))
        counts = np.array([np.bincount(r, minlength=size) for r in draw])
        for name in result["intervals"]:
            face, pair = name.split("/")
            a, b = pair.split("-")
            y = np.array([r[face + "/" + a] - r[face + "/" + b] for r in by])
            observed[name] += y.sum() / size / 8
            boot[name] += counts @ y / size / 8
    assert len(boot) == 20
    interaction = boot["jpeg/automatic-raw"] - boot["square/automatic-raw"]
    np.testing.assert_allclose(
        np.percentile(interaction, [2.5, 97.5]),
        result["interaction"]["ci"],
        atol=2e-12,
        rtol=0.0,
    )
    assert (
        abs(
            result["interaction"]["delta"]
            - observed["jpeg/automatic-raw"]
            + observed["square/automatic-raw"]
        )
        < 2e-12
    )
    independent = s.read("photos", result["photos"])
    samples = list(c.consume(s.W / "natural.jsonl.gz", independent["rows"]))
    assert len({k["source"] for k in samples}) == len(samples)
    real = [k for k in samples if not k["skip"]]
    assert len(real) == result["natural"]["inputs"]
    moved = sum(k["changed"] for k in real)
    assert moved == result["natural"]["moved"]
    for name, v in boot.items():
        rec = result["intervals"][name]
        assert abs(observed[name] - rec["delta"]) < 1e-12
        np.testing.assert_allclose(
            np.percentile(v, [2.5, 97.5]), rec["ci"], atol=1e-12, rtol=0
        )
    tests = [
        np.percentile(boot["grids/automatic-raw"], 2.5) > 0,
        np.percentile(boot["proportional/automatic-raw"], 2.5) > -0.03,
        np.percentile(boot["grids/automatic-ridge"], 2.5) > -0.03,
        np.percentile(boot["proportional/automatic-ridge"], 2.5) > -0.03,
        len(real) >= max(256, moved * 50),
        min(pos["square"], pos["jpeg"]) * 10 >= 9 * len(grades),
        pos["proportional"] * 20 <= len(grades),
        sum(rotated.values()) * 20 <= 3 * len(grades),
    ]
    assert all(tests) == result["recommend"]
    s.publish(
        "recount",
        t,
        result["bindings"] | s.bind(s.path("result"), s.R / "recount.py"),
        result=pin,
        passed=True,
        reply_checks=logical,
        physical=n,
        compared=len(reported),
        intervals=len(boot) + 1,
        natural=len(real),
        moved=moved,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
