"""A second calculation from questions, answers and camera ledgers.

Use bit-vector edit distance, coordinates tested against unmerged crops, and
title multiplicities in place of the primary differences in sampled arrays.
"""

from collections import Counter, defaultdict
from itertools import product
import re
import sys
import unicodedata as ud
import numpy as np
from . import study as s

LANG = ("de", "es", "vi")
MODES = ("flat", "parts", "displaced", "typed")
FACES = ("Sans-Regular", "Serif-Regular")


def squash(text):
    return " ".join(ud.normalize("NFC", text or "").split())


def distance(first, second):
    if not first:
        return len(second)
    mask = {}
    for i, x in enumerate(first):
        mask[x] = mask.get(x, 0) | (1 << i)
    size = len(first)
    last = 1 << (size - 1)
    pos, neg = -1, 0
    for y in second:
        equal = mask.get(y, 0)
        possible = equal | neg
        both = (((equal & pos) + pos) ^ pos) | equal
        higher = neg | ~(both | pos)
        lower = pos & both
        size += bool(higher & last) - bool(lower & last)
        higher = (higher << 1) | 1
        pos = (lower << 1) | ~(possible | higher)
        neg = higher & possible
    return size


def measure(page, expected, crops, centres):
    places = {i for i, v in enumerate(centres) if v is not None}
    kept = set()
    for rect in crops:
        if rect:
            left, top, right, bottom = rect
            for i in places:
                x, y = centres[i]
                if left <= x < right and top <= y < bottom:
                    kept.add(i)
    possibilities = [
        set(range(m.start(), m.start() + len(expected))) & places
        for m in re.finditer("(?=" + re.escape(expected) + ")", page)
    ]
    return int(
        any(
            span and len(span & kept) * 5 >= len(span | kept) * 4
            for span in possibilities
        )
    )


def wordscore(ref, text):
    def units(line):
        return re.findall(r"\w+|[^\s\w]", squash(line))

    x = units(ref)
    y = units(text)
    total = len(x) + len(y)
    matched = 0
    for v in x:
        if v in y:
            y.remove(v)
            matched += 1
    return 2 * matched / total if total else 0.0


def check_rows(result):
    end = s.read("reopen", result["reopen"])
    population = s.read("population", end["population"])
    reply = s.read("replies", end["answers"])
    camera = s.read("capture", end["capture"])
    printings = s.read("print", camera["print"])
    for parent in (printings, reply, camera):
        for k in parent["files"]:
            s.file(parent, k)
    text = {r["rank"]: r for r in s.rows(population, "requests.gz")}
    refs = {r["rank"]: r["gold"] for r in s.rows(population, "keys.gz")}
    traces = {
        (r["rank"], r["mode"], r["face"], r["kind"]): r
        for r in s.rows(camera, "strips.gz")
    }
    coords = {
        (r["rank"], r["face"]): r["centres"]["p"]
        for r in s.rows(printings, "locations.gz")
    }
    by_lang = defaultdict(dict)
    totals = Counter()
    for d, out in zip(
        s.rows(reply, "decisions.gz"), s.rows(result, "outcomes.gz"), strict=True
    ):
        rank = d["rank"]
        key, mode, face = d["lang"], d["mode"], d["face"]
        original = text[rank]
        assert original["lang"] == key and key in LANG and mode in MODES
        assert all(d[k] == out[k] for k in ("rank", "mode", "face", "lang"))
        case = by_lang[key].setdefault(original["title"], {})
        assert (mode, face) not in case
        keep = out["qa"]
        answer = d["reply"]
        words = squash(answer["text"]) if answer else ""
        exact = int(
            bool(answer and answer["status"] == "answer" and words in refs[rank])
        )
        nf = max(wordscore(r, words) for r in refs[rank])
        assert exact == keep["exact"] and abs(nf - keep["f1"]) < 1e-12
        held = int(any(x in "óüàảếợ" for x in original["p"] + original["q"]))
        assert held == out["held"]
        record = dict(
            exact=exact,
            f1=nf,
            target=keep["target_held"],
            held=held,
            cover=keep["available"],
        )
        totals["questions"] += 1
        totals["responses"] += int(answer is not None)
        if mode in ("flat", "parts"):
            record.update(chars=0, edits=0, located=0)
            for name in ("p", "q"):
                request = traces[rank, mode, face, name]
                actual = original[name]
                proposal = squash(request["labels"])
                diff = distance(actual, proposal)
                stamp = out["camera"][name]
                assert len(actual) == stamp["chars"] and diff == stamp["edits"]
                assert stamp["given"] == sum(actual.count(x) for x in "óüàảếợ")
                assert stamp["given"] == stamp["same"] + sum(
                    stamp["changed_" + x] + stamp["lost_" + x] for x in "óüàảếợ"
                )
                totals["edit_pairs"] += 1
                totals["chars"] += len(actual)
                record["chars"] += len(actual)
                record["edits"] += diff
            if exact:
                a, b = answer["interval"]
                source = traces[rank, mode, face, "p"]
                cuts = source["trail"]["cuts"][a:b]
                record["located"] = measure(
                    original["p"], words, cuts, coords[rank, face]
                )
                totals["locations"] += 1
            assert record["located"] == keep["located"]
        case[mode, face] = record
    return by_lang, totals


def calculate(by_lang, record):
    error = 0.0
    movement = {}
    for lang in LANG:
        data = list(by_lang[lang].values())
        n = len(data)
        assert n >= 64
        summary = record["report"][lang]
        rng = np.random.Generator(np.random.PCG64(30270501))
        histogram = np.asarray(
            [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(10000)]
        )
        base = np.vstack((np.ones(n), histogram))

        def totals(arm, key):
            cols = ("",) if arm == "typed" else FACES
            values = np.asarray([sum(d[arm, f][key] for f in cols) for d in data])
            return base @ values

        for arm in MODES:
            info = summary["table"][arm]
            assert totals(arm, "exact")[0] == info["qa"]["exact"]
            if arm in ("flat", "parts"):
                assert totals(arm, "located")[0] == info["qa"]["located"]
                for k in ("chars", "edits"):
                    assert totals(arm, k)[0] == info["camera"][k]
        for name, metric, left, right in (
            ("edit_reduction", "edits", "flat", "parts"),
            ("exact", "exact", "parts", "flat"),
            ("located", "located", "parts", "flat"),
            ("f1", "f1", "parts", "flat"),
            ("contrast", "exact", "parts", "displaced"),
        ):
            delta = totals(left, metric) - totals(right, metric)
            gain = (
                delta * 100 / totals("flat", "chars")
                if metric == "edits"
                else delta / (2 * n)
            )
            estimate = summary["comparisons"][name]
            saved = [estimate[x] for x in ("point", "low", "high")]
            calc = [gain[0], *np.percentile(gain[1:], [2.5, 97.5])]
            error = max(error, float(np.abs(np.subtract(saved, calc)).max()))
        stats = Counter()
        for item, face in product(data, FACES):
            a = item["flat", face]
            b = item["parts", face]
            typed = item["typed", ""]
            assert a["held"] == b["held"] and a["target"] == b["target"]
            for k in ("exact", "located", "cover"):
                direction = "gain" if a[k] < b[k] else "loss" if a[k] > b[k] else "tie"
                stats[k + "_" + direction] += 1
                stats[k + "_" + direction + "_held_in_gold"] += a["target"]
            stats["typed_hit_parts_miss"] += typed["exact"] and not b["exact"]
            stats["typed_hit_parts_miss_available"] += int(
                typed["exact"] and not b["exact"] and b["cover"]
            )
            stats["both_no_match_with_option"] += int(
                b["cover"] and not b["exact"] and not typed["exact"]
            )
            stats["parts_only_vs_typed"] += int(b["exact"] and not typed["exact"])
            stats["parts_cannot_copy"] += 1 - b["cover"]
            stats["parts_available_inexact"] += int(b["cover"] and not b["exact"])
            stats["new_exact_available_in_control"] += int(
                b["exact"] and not a["exact"] and a["cover"]
            )
            stats["new_located_available_in_control"] += int(
                b["located"] and not a["located"] and a["cover"]
            )
        movement[lang] = dict(stats)
    assert error < 1e-12
    return movement, error


def main(pin):
    t, b = s.begin(
        "check", s.path("result"), s.R / "check.py", "tests/test_letter_recount.py"
    )
    result = s.read("result", pin)
    by_lang, totals = check_rows(result)
    assert totals["questions"] == result["rows"]
    movement, error = calculate(by_lang, result)
    print(totals, error, flush=True)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        totals=totals,
        within=error,
        intervals=15,
        transitions=movement,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
