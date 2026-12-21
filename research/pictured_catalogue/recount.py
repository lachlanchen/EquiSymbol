"""Recount stopped answers from the archived glyph packets and the book.

No reuse of the scoring functions. Family intersections come from sets of
successful question addresses. Bootstrap is a frequency matrix product.
"""

from collections import defaultdict
from math import isclose
import sys
from zipfile import ZipFile
import numpy as np

from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import volume
from radial.ilm.tokens import lexicon
from . import study as s
from .study import c

SEGMENTS = (("en", False), ("en", True), ("zh", False), ("zh", True))
CONDITIONS = {
    "greedy": ("greedy", False),
    "pooled": ("pooled", False),
    "crossed": ("greedy", True),
    "both": ("pooled", True),
}
CONTROLS = ("pooled_clear", "crossed_clear", "greedy_clear", "both_blind")
ORDER = ("oracle", "bronze", "spring_autumn", "warring_states", "seal", "clerical")


def evaluate(ref, obs, prior, zipfile, key, truth):
    if ref["reverse"]:
        truth = list(reversed(truth))
    assert truth == key["goal"]
    board = obs["direction"]["trials"]
    diff = [
        (x["logits"][0] - x["logits"][1]) * (1 if i in (0, 2) else -1)
        for i, x in enumerate(board)
    ]
    assert len(diff) == 4
    valid = {}
    for a, (selection, many) in CONDITIONS.items():
        turn = (sum(diff) if many else diff[0]) < 0
        title = obs["titles"][selection]["name"]
        right = title == ref["title"]
        match = turn == ref["reverse"]
        arm = obs["arms"][a]
        assert turn == arm["reverse"]
        for v in ("clear", "blind"):
            trace = arm["outputs"].get(v)
            completed = trace is not None and trace["stop"] == "stop"
            marks = []
            if completed:
                raw = zipfile.read(trace["payload"] + ".eqg")
                assert c.digest(raw) == trace["payload"]
                packet = Carrier.receive(lexicon(), raw)
                assert not packet.corrections
                marks = [x.digest for x in packet.ink.cells]
                assert marks == trace["marks"]
                if right:
                    assert marks == [ref["rows"][i - 1] for i in trace["rows"]]
            assert completed == (arm["status"] == "opened")
            valid[a + "_" + v] = dict(
                name=right,
                direction=match,
                page=bool(right and completed),
                bag=bool(right and sorted(marks) == sorted(truth)),
                exact=bool(right and marks == truth),
            )
    if prior:
        ans = prior["answers"]["photo"]
        v = ans["scores"]["explicit"]["clear"]
        valid["earlier"] = dict(
            name=ans["title"],
            direction=ans["direction"],
            page=ans["title"] and ans["opened"] == "opened",
            bag=v["unordered"],
            exact=v["good"],
        )
    assert valid == key["metrics"]
    x = obs["titles"]["pooled"]["decision"]
    flags = key["coded"]
    assert flags == dict(
        covered=x["name"] is not None,
        certified=x["certified"],
        stable=x["stable"],
        coarse=x["coarse"],
        right_if_certified=x["certified"] and x["name"] == ref["title"],
        changed_name=obs["titles"]["greedy"]["name"] != x["name"],
        changed_direction=(diff[0] < 0) != (sum(diff) < 0),
        tied_direction=sum(diff) == 0,
        zero_first=diff[0] == 0,
        different_trials=min(diff) < 0 <= max(diff),
        at_limit=len(x["visited"]) == 17,
    )
    return valid


def distribution(n):
    # Re-express each bootstrap draw by multiplicities, independent of columns.
    gen = np.random.Generator(np.random.PCG64(1200416))
    return (
        np.stack(
            [np.bincount(gen.integers(0, n, n), minlength=n) for _ in range(10000)]
        ).astype(float)
        / n
    )


def compare(counts, values, report):
    sorted_values = np.sort(counts @ values)
    lo = 0.025 * sorted_values[249] + 0.975 * sorted_values[250]
    hi = 0.975 * sorted_values[9749] + 0.025 * sorted_values[9750]
    assert report["n"] == len(values) and isclose(
        float(np.mean(values)), report["mean"], abs_tol=1.0e-13
    )
    assert (
        max(abs(x - y) for x, y in zip((lo, hi), report["interval"], strict=True))
        < 1.0e-12
    )
    return float(lo)


def verify(records, report):
    population = sorted({r[0] for r in records})
    n = len(population)
    assert n == report["families"] and 4 * n == len(records) == report["questions"]
    groups = defaultdict(set)
    credit = defaultdict(set)
    flags = defaultdict(int)
    for family, language, rev, form, detail, signal in records:
        groups[form].add(family)
        for arm, metrics in detail.items():
            for field, val in metrics.items():
                if val:
                    credit[arm, field, language, rev].add(family)
        for k, v in signal.items():
            flags[k] += int(v)
    assert len(groups) == report["forms"] and sum(map(len, groups.values())) == n
    assert dict(flags) == report["names"]
    complete = {}
    for arm, cells in report["methods"].items():
        for field, logged in cells.items():
            sets = [credit[(arm, field) + key] for key in SEGMENTS]
            held = [set.intersection(*sets), sets[0] & sets[1], sets[2] & sets[3]]
            assert [len(x) for x in held] == [logged[k] for k in ("all", "en", "zh")]
            assert sum(map(len, sets)) == logged["response"]
            assert [len(x) for x in sets] == logged["sides"]["en"] + logged["sides"][
                "zh"
            ]
            if field == "exact":
                complete[arm] = np.array(
                    [
                        [float(f in z) for z in held]
                        + [sum(f in z for z in sets) * 0.25]
                        for f in population
                    ]
                )
    take_family = distribution(n)
    take_wording = distribution(len(groups))
    passes = {}
    controls = set(CONTROLS) | ({"earlier"} if "earlier" in complete else set())
    assert controls == set(report["comparisons"])
    total = 0
    for arm in sorted(controls):
        delta = complete["both_clear"] - complete[arm]
        for j, label in enumerate(("all", "en", "zh", "response")):
            x = delta[:, j]
            y = np.array(
                [
                    np.mean(
                        [x[i] for i, f in enumerate(population) if f in groups[form]]
                    )
                    for form in sorted(groups)
                ]
            )
            paired = report["comparisons"][arm][label]
            assert (paired["gains"], paired["losses"]) == (np.sum(x > 0), np.sum(x < 0))
            low = compare(take_family, x, paired["families"])
            compare(take_wording, y, paired["wording"])
            if j == 0:
                passes[arm] = low > 0
            total += 2
    assert report["passes"] == passes
    return passes, int(sum(complete["both_clear"][:, 0])), total


def main(pin):
    t = s.begin("recount")
    result = s.read("result", pin)
    signed = result["bindings"]
    data = s.read("answers", signed[str(s.path("answers"))])
    check = s.read("verified", signed[str(s.path("verified"))])
    assert data["files"] == check["signals"] and check["exact_equal"]
    for file, digest in data["files"].items():
        c.check(s.OUTPUT / file, digest)
    previous = c.read(c.BASE / "reading-intention" / "result.json", s.SCORED)
    earlier = {
        (r["rank"], r["lang"], r["reverse"]): r
        for r in c.consume(
            c.HOME / "reading-intention/checked.jsonl.gz", previous["ledger"]
        )
        if r["group"] == "fresh"
    }
    source = s.read("sources", signed[str(s.path("sources"))])
    reference = list(c.consume(s.REFERENCE, source["files"]["references.jsonl.gz"]))
    output = {
        r["id"]: r
        for r in c.consume(
            s.OUTPUT / "answers.jsonl.gz", data["files"]["answers.jsonl.gz"]
        )
    }
    booklets = list(c.consume(s.W / "graded.jsonl.gz", result["ledger"]))
    panels = defaultdict(list)
    assert len(output) == len(reference) == data["total"] and len(earlier) == 512
    targets = {}
    with ZipFile(s.OUTPUT / "drawings.zip") as archive, volume.library() as book:
        for ref, key in zip(reference, booklets, strict=True):
            assert all(
                ref[k] == key[k]
                for k in ("id", "cohort", "ordinal", "language", "reverse", "form")
            )
            family = ref["family"]
            if family not in targets:
                table, _ = volume.table(book, book.lookup(ref["title"]))
                assert [x.ink.digest for x in table.rows] == ref["rows"]
                targets[family] = [
                    q.ink.digest
                    for stage in ORDER
                    for q in table.rows
                    if q.field == stage
                ]
                assert len(targets[family]) >= 3
            group = ref["cohort"]
            prior = (
                earlier.pop((ref["rank"], ref["language"], ref["reverse"]))
                if group == "previous"
                else None
            )
            detail = evaluate(
                ref, output.pop(ref["id"]), prior, archive, key, targets[family]
            )
            panels[group].append(
                (
                    ref["ordinal"],
                    ref["language"],
                    ref["reverse"],
                    ref["form"],
                    detail,
                    key["coded"],
                )
            )
    assert not output and not earlier and len(targets) * 4 == len(booklets)
    a, old, count1 = verify(panels["previous"], result["panels"]["previous"])
    b, fresh, count2 = verify(panels["transfer"], result["panels"]["transfer"])
    n = len(panels["transfer"]) // 4
    valid = n >= 64
    ready = valid and a["earlier"] and 2 * fresh > n and b["both_blind"]
    selection = result["decision"]
    assert selection["recommend"] == ready and selection["pooling_advantage"] == (
        valid and b["crossed_clear"]
    )
    assert selection["direction_advantage"] == (valid and b["pooled_clear"])
    s.publish(
        "recount",
        t,
        c.pins([s.A / "protocol.md", s.R / "recount.py", s.path("result")]),
        intervals=count1 + count2,
        matched=len(booklets),
        families=len(targets),
        methods_per_case=8,
        previous=old,
        transfer=fresh,
        decision=selection,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
