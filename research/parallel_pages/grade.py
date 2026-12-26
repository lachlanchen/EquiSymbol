"""Score all independent readings and paired uncertainty by aligned source."""

import sys
import unicodedata
import numpy as np

from research.visual_dialogue import common as c
from . import study as s, project, seal

ROWS = s.W / "scores.jsonl.gz"
MEAN = "equal_language"


def parse(text, stop):
    if stop not in c.STOP or text is None:
        return -1
    x = unicodedata.normalize("NFKC", text).strip().upper()
    return "ABCD".find(x) if len(x) == 1 else -1


def marks(answer, correct, reverse):
    stop = answer["stop"]
    letter = parse(answer["text"], stop)
    valid = letter >= 0
    chosen = 3 - letter if reverse and valid else letter
    return dict(
        letter=letter,
        chosen=chosen,
        closed=stop in c.STOP,
        cap=stop == "cap",
        valid=valid,
        correct=valid and chosen == correct,
    )


def keyset(selection, turns):
    keys = {}
    # The original source order can differ across editions. Use URL and number.
    for lang in s.LANG:
        path, digest = s.SOURCES[lang]
        assert selection["inputs"][lang] == digest
        with c.check(path, digest).open("rb") as file:
            for line in file:
                rec = c.orjson.loads(line)
                assert rec["dialect"] == lang
                key = (c.digest(rec["link"]), lang, rec["question_number"])
                assert key not in keys and str(rec["correct_answer_num"]) in tuple(
                    "1234"
                )
                keys[key] = rec
    assert len(keys) == 2700
    result = []
    for idx, turn in enumerate(turns):
        block, slot = divmod(idx, 2)
        address = selection["roster"][block]
        lang = address["lang"]
        number = address["numbers"][slot]
        rec = keys[address["article"], lang, number]
        assert c.digest(rec["question"]) == address["questions"][slot]
        options = [c.digest(rec["mc_answer" + str(i)]) for i in range(1, 5)]
        assert options == address["options"][slot]
        assert c.digest(rec["flores_passage"]) == address["page_sha"]
        assert turn["id"] == c.digest(address["rank"] + "/" + lang + "/" + str(number))
        assert (turn["row"], turn["lang"], turn["ordinal"], turn["number"]) == (
            idx,
            lang,
            block // 3,
            number,
        )
        result.append(int(rec["correct_answer_num"]) - 1)
    assert len(result) == selection["selected"] * 6
    return result


def score(cache, reading, verified, keys):
    by_reader = {}
    for arm, report in reading["reports"].items():
        inspected = {}

        def collect():
            for entry in seal.walk(cache, arm, report, pixels=False):
                addr = (entry["row"], entry["view"])
                if addr in inspected:
                    raise ValueError("Duplicate")
                inspected[addr] = entry
                yield entry

        assert seal.count(collect(), len(cache.turns)) == verified[arm]
        by_reader[arm] = inspected
    rows = []
    for j, t in enumerate(cache.turns):
        for arm, outputs in by_reader.items():
            responses = {}
            for view in s.ROUTES:
                it = outputs[j, view]
                responses[view] = marks(
                    it["record"], keys[j], view == "reverse"
                ) | dict(
                    packet=it["packet"], marks=it["marks"], stop=it["record"]["stop"]
                )
            rows.append(
                dict(
                    arm=arm,
                    row=j,
                    id=t["id"],
                    lang=t["lang"],
                    ordinal=t["ordinal"],
                    target=keys[j],
                    answers=responses,
                )
            )
    return rows


def rates(n, observation, idx):
    x = np.asarray(observation, dtype=np.float64)
    assert x.shape == (n,) and np.isfinite(x).all()
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return dict(estimate=float(x.mean()), lower=float(lo), upper=float(hi))


def reduce(rows, n):
    seen = {(r["arm"], r["row"]): r for r in rows}
    assert len(seen) == len(rows) == n * 18
    assert all(
        row["lang"] == s.LANG[(row["row"] // 2) % 3]
        and row["ordinal"] == row["row"] // 6
        for row in rows
    )
    idx = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, size=(10_000, n))
    data = {}
    summary = {}
    for arm in s.ARMS:
        record = [seen[arm, i]["answers"] for i in range(n * 6)]
        metrics = {view: {} for view in s.ROUTES}
        for view, group in metrics.items():
            for key in ("closed", "cap", "valid", "correct", "chosen"):
                group[key] = np.array([r[view][key] for r in record]).reshape(n, 3, 2)
        p, r = metrics["print"], metrics["reverse"]
        both = p["correct"] & r["correct"]
        comparable = p["valid"] & r["valid"]
        different = comparable & (p["chosen"] != r["chosen"])
        complete = both.all(axis=-1)
        data[arm] = {
            "both_orders": both,
            "whole_page": complete,
            "print": p["correct"],
            "exchange": metrics["exchange"]["correct"],
            "typed": metrics["typed"]["correct"],
        }
        doc = {}
        for language in (*s.LANG, MEAN):
            col = slice(None) if language == MEAN else s.LANG.index(language)
            views = {}
            for view, group in metrics.items():
                values = {
                    k: int(x[:, col].sum()) for k, x in group.items() if k != "chosen"
                }
                values["questions"] = int(group["valid"][:, col].size)
                values["invalid_closed"] = values["closed"] - values["valid"]
                values["unscorable_as_letters"] = values["questions"] - values["valid"]
                assert values["closed"] + values["cap"] == values["questions"]
                views[view] = values
            doc[language] = dict(
                views=views,
                comparable=int(comparable[:, col].sum()),
                discordant=int(different[:, col].sum()),
                both=int(both[:, col].sum()),
                whole=int(complete[:, col].sum()),
                pages=int(complete[:, col].size),
                rates={
                    name: rates(n, value[:, col].reshape(n, -1).mean(1), idx)
                    for name, value in data[arm].items()
                },
            )
        summary[arm] = dict(languages=doc, all_twelve=int(complete.all(1).sum()))
    comparisons = {}
    for arm, other, metric, control in (
        ("plane", "original", "both_orders", "both_orders"),
        ("plane", "ink", "both_orders", "both_orders"),
        ("ink", "original", "both_orders", "both_orders"),
        *((k, k, "print", "exchange") for k in s.ARMS),
        *((k, k, "print", "typed") for k in s.ARMS),
    ):
        diff = data[arm][metric].astype(int) - data[other][control].astype(int)
        name = f"{arm}.{metric}-{other}.{control}"
        comp = {}
        for lang in (*s.LANG, MEAN):
            v = diff if lang == MEAN else diff[:, s.LANG.index(lang)]
            comp[lang] = dict(
                **rates(n, v.reshape(n, -1).mean(1), idx),
                gains=int((v > 0).sum()),
                losses=int((v < 0).sum()),
                ties=int((v == 0).sum()),
            )
        comparisons[name] = comp
    limits = {
        "plane.both_orders-original.both_orders": 0.0,
        "plane.both_orders-ink.both_orders": -0.03,
        "plane.print-plane.exchange": 0.0,
    }
    passed = {k: comparisons[k][MEAN]["lower"] > v for k, v in limits.items()}
    return dict(
        articles=n,
        arms=summary,
        contrasts=comparisons,
        thresholds=limits,
        passed=passed,
        joint=all(passed.values()),
        seed=s.SEED,
        draws=len(idx),
    )


def main(pin):
    t = s.begin("result")
    fixed = s.read("sealed", pin)
    reading, data = seal.closed(fixed["write"])
    assert (
        fixed["inputs"] == reading["inputs"] and fixed["articles"] == data["articles"]
    )
    selection = s.read("selection", data["selection"])
    scope = fixed["bindings"] | s.bind(s.R / "grade.py", s.path("sealed"))
    with project.Cache(data) as cache:
        keys = keyset(selection, cache.turns)
        rows = score(cache, reading, fixed["verified"], keys)
    summary = reduce(rows, data["articles"])
    digest = c.rows(ROWS, rows)
    s.publish("result", t, scope, sealed=pin, private=digest, **summary)
    print(summary["passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
