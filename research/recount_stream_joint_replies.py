"""Re-derive original-ink success, article assignment and paired decisions on unseen drawings."""

from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
import sqlite3
import numpy as np

from research import audit_stream_dialogue as verify
from research import emit_stream_joint_replies as source
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from radial.stream_dialogue_binding import LAYOUTS

KEYS = ("retrieved", "pictures", "main", "full_statement", "strict", "formation", "all_views")
PRIMARY = "full_statement"
LANGS = ("en", "zh")
RESULT = source.OUT / "recount.json"


def facts():
    data = source.data
    assert sha(data.KEY) == read(data.REPORT)["key"]
    catalog = []
    with data.art.reader() as original:
        lib = data.Edition(original)
        for ref in read(data.KEY):
            p = lib.lookup(ref["head"])
            assert p and p.group == ref["family"] and ref["record"] == data.h(p.text())
            found = []
            for name, key in verify.WHICH:
                for j, s in enumerate(p.sections, 1):
                    if (
                        s["source"] == name
                        and s["head"] == p.head
                        and key not in s["abridged"]
                        and s["facts"].get(key)
                    ):
                        found.append((key, j, s["facts"][key]))
            a, b, c = found[0]
            assert ref["statement"] == c + f" [{b}]"
            catalog.append((ref, found))
    assert len(catalog) == 128
    return catalog


def recalc(arm, item, layout, ref, markers, choice, raw, expected):
    if raw is None:
        assert choice["record"] is None and not any(expected.values())
        return {k: False for k in expected}
    grades = verify.grade(
        dict(arm=arm, layout=layout, reverse=item["reverse"]), raw, ref, choice, markers
    )
    txt = raw["raw"] or ""
    field, index, phrase = markers[0]
    rest = txt.replace(phrase + f" [{index}]", "").replace(f"[{index}] " + phrase, "")
    outside = bool(
        rest != txt
        and ref["head"] in rest
        and verify.syllables(rest) & verify.syllables(ref["pronunciation"])
    )
    grades.update(
        strict=bool(grades[PRIMARY] and outside), formation=bool(grades[PRIMARY] and field != "hint")
    )
    assert all(bool(grades[k]) == v for k, v in expected.items())
    return grades


def matched(db, table):
    rng = np.random.default_rng(849212)
    pick = rng.integers(128, size=(10000, 128))
    maximum = 0.0
    samples = 0
    for key in KEYS:
        x = np.zeros((2, 2, 128), int)
        for a, arm in enumerate(("native", "small")):
            for z, lang in enumerate(LANGS):
                records = db.execute(
                    f"select grp,count(*),min({key}) from votes where arm=? and lang=? group by grp order by grp",
                    (arm, z),
                ).fetchall()
                assert len(records) == 128 and all(
                    f == i and count == 2 for i, (f, count, r) in enumerate(records)
                )
                x[a, z] = [r for f, count, r in records]
                assert x[a, z].sum() == table["scores"][arm][lang]["paired"][key]
            assert int(np.sum(x[a, 0] * x[a, 1])) == table["scores"][arm]["all_four"][key]
        for z, lang in enumerate(LANGS):
            expected = table["compact_minus_native"][lang][key]
            v = x[1, z] - x[0, z]
            dist = np.sort(v[pick].sum(1) / 128.0)
            low = dist[249] * 0.025 + dist[250] * 0.975
            high = dist[9749] * 0.975 + dist[9750] * 0.025
            assert (
                int((v == 1).sum()) == expected["gains"] and int((v == -1).sum()) == expected["losses"]
            )
            maximum = max(
                maximum,
                abs(low - expected["low"]),
                abs(high - expected["high"]),
                abs(v.mean() - expected["estimate"]),
            )
            samples += 1
    assert maximum < 1e-12
    return samples, maximum


def main(primary, single):
    t = perf_counter()
    cg = cpu()
    grade = source.OUT / "result.json"
    serial = source.OUT / "interactive.json"
    assert __debug__ and not RESULT.exists() and sha(grade) == primary and sha(serial) == single
    card = read(grade)
    second = read(serial)
    assert second["grade"] == primary
    prompts, choices, pages, actions = source.frozen(card["freeze"])
    refs = facts()
    joints = source.writer.compare.lexicons()
    totals = Counter()
    scores = source.PRIVATE / "scored"
    judgments = {
        (r["arm"], r["example"]): r
        for r in load_rows(scores / "checks.jsonl.gz", card["files"]["checks"])
    }
    pictures = {
        (r["arm"], r["id"]): r for r in load_rows(scores / "pixels.jsonl.gz", card["files"]["pixels"])
    }
    assert len(judgments) == 1024
    articles = source.paths("index")[1]
    page_for = {(r["example"], r["layout"]): r for r in pages}
    assert len(page_for) == len(pages)
    db = sqlite3.connect(":memory:")
    db.execute(
        "create table votes(arm text,lang integer,grp integer,"
        + ",".join(k + " integer" for k in KEYS)
        + ")"
    )
    for arm, joint in zip(("native", "small"), joints, strict=True):
        cache = {}
        for i, (q, c) in enumerate(zip(prompts, choices, strict=True)):
            r = judgments[arm, i]
            ref, notes = refs[i // 4]
            assert (ref["index"], r["index"], q["index"], q["language"], r["reverse"]) == (
                i // 4,
                i // 4,
                i // 4,
                (i // 2) % 2,
                i % 2,
            )
            assert r["field"] == notes[0][0]
            flags = {}
            for mode in LAYOUTS:
                answer = None
                page = page_for.get((i, mode))
                if page is not None:
                    place = page["article"]
                    if place not in cache:
                        sheet = source.writer.lookup.restore(joints[0], articles, place)
                        cache[place] = {v.digest: v for v in sheet.cells if v.text is None}
                    tiles = cache[place]
                    assert list(tiles) == page["bank"]
                    current = actions[arm][page["id"]]
                    answer = verify.reconstruct(current, arm, joint, list(tiles.values()))
                    original = pictures.pop((arm, page["id"]))
                    assert all(original[k] == v for k, v in answer.items())
                    totals["actions"] += len(current["actions"])
                    totals["images"] += len(answer["images"])
                    totals["rendered"] += 1
                else:
                    totals["no_article"] += 1
                flags[mode] = recalc(arm, q, mode, ref, notes, c, answer, r["rows"][mode])
                totals["verified"] += 1
            all_views = all(it[PRIMARY] for it in flags.values())
            assert r["all_views"] == all_views
            z = flags["intact"]
            z["all_views"] = all_views
            db.execute(
                "insert into votes values(" + ",".join(["?"] * (len(KEYS) + 3)) + ")",
                [arm, q["language"], q["index"], *[int(z[k]) for k in KEYS]],
            )
        print(arm, totals["verified"], flush=True)
    assert not pictures
    sets, err = matched(db, card)
    db.close()
    repeats = list(load_rows(source.PRIVATE / "replayed/checks.jsonl.gz", second["checks"]))
    assert len(repeats) == len({(r["arm"], r["index"]) for r in repeats}) == 64
    for arm in ("native", "small"):
        for z, label in enumerate(LANGS):
            part = [r for r in repeats if r["arm"] == arm and r["index"] // 2 % 2 == z]
            assert len(part) == 16
            for r in part:
                assert r["paired"] == judgments[arm, r["index"]]["rows"]["intact"]
            a, b = np.array([[r["paired"][PRIMARY], r["individual"][PRIMARY]] for r in part], int).T
            row = second["answers"][arm]["by_language"][label]
            assert (a.sum(), b.sum(), (a > b).sum(), (a < b).sum()) == (
                row["batch_pass"],
                row["pass"],
                row["losses"],
                row["gains"],
            )
    win = all(
        card["compact_minus_native"][z][PRIMARY]["low"] > 0
        and card["scores"]["small"][z]["paired"][PRIMARY] >= 64
        and second["answers"]["small"]["by_language"][z]["losses"] <= 1
        for z in LANGS
    )
    assert win == second["prefer_compact"]
    write(
        RESULT,
        dict(
            primary=primary,
            serial=single,
            checker=sha(Path(__file__)),
            counts=totals,
            intervals=sets,
            max_error=err,
            preferred_compact=win,
            repeated_requests=len(repeats),
            cost=receipt(cg, t),
        ),
    )
    print(sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
