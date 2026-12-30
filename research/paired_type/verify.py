"""Reconstruct private bilingual spelling and design effects from the optical packets."""

from zipfile import ZipFile
from itertools import combinations
import re
import sys
import unicodedata as ud

import numpy as np

from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import study as s, grade as g, emit as e
from .study import c


def remove(text):
    return re.sub(r"\s+", "", text)


def visual(text):
    body = ud.normalize("NFKC", text).casefold()
    return "".join(letter for letter in body if letter.isalnum() or letter == "\ufffc")


def distance(source, target):
    # Unit edit distance by the bit-vector recurrence of Myers.
    m = len(source)
    if m == 0:
        return len(target)
    high = 1 << (m - 1)
    pattern = {}
    for j, ch in enumerate(source):
        pattern[ch] = pattern.get(ch, 0) | (1 << j)
    above, below = -1, 0
    edits = m
    for ch in target:
        same = pattern.get(ch, 0)
        take = same | below
        z = (((same & above) + above) ^ above) | same
        right = below | ~(z | above)
        left = above & z
        if right & high:
            edits += 1
        elif left & high:
            edits -= 1
        right = (right << 1) | 1
        above = (left << 1) | ~(take | right)
        below = right & take
    return edits


def compare(answer, references, zh):
    if not answer:
        return False, 0.0
    success = remove(answer) in {remove(r) for r in references}

    def terms(x):
        return list(remove(x)) if zh else re.findall(r"\S+", x)

    best = 0.0
    seq = terms(answer)
    for ref in references:
        expected = terms(ref)
        remaining = list(expected)
        for label in seq:
            if label in remaining:
                remaining.remove(label)
        best = max(
            best, 2 * (len(expected) - len(remaining)) / (len(seq) + len(expected))
        )
    return success, best


def letters(packet, z):
    data = z.read(packet["sha"])
    assert c.digest(data) == packet["sha"]
    reply = Carrier.receive(lexicon(), data)
    assert (
        len(reply.characters) == packet["marks"]
        and len(reply.unidentified) == packet["unknown"]
    )
    return reply.characters


def restore(row, docs, refs, z, label):
    index = row["position"]
    d = docs[index]
    source = d["donor"] if row["displaced"] else index
    condition = row["method"] + ("_other" if row["displaced"] else "")
    assert source == row["read"]
    assert (index, d["id"], d["key"], condition, row["view"]) == tuple(
        label[k] for k in ("i", "id", "key", "trial", "view")
    )
    table = []
    for j, answer in enumerate(row["events"]):
        available = answer["stop"] == "complete"
        text = None
        if available:
            ink = letters(answer["answer"], z)
            if None not in ink:
                text = "".join(ink)
        targets = refs[d["id"]]["targets"][j]
        expected = [d["passage"][a:b] for a, b in targets]
        exact, f1 = compare(text, expected, d["key"].startswith("zh-"))
        one = label["events"][j]
        assert (exact, f1, available, text is not None) == tuple(
            one[k] for k in ("exact", "f1", "delivered", "readable")
        )
        table.append([exact, f1, available, text is not None])
    body = visual(docs[source]["passage"])
    first = row["events"][0]
    viewed = ""
    if first["stop"] == "complete":
        observed = letters(first["page"], z)
        viewed = visual("".join(x if x is not None else "\ufffc" for x in observed))
    edit = distance(body, viewed)
    assert edit == label["edits"] and len(body) == label["marks"]
    exact_both = all(r[0] for r in table)
    assert exact_both == label["both"]
    means = np.mean(table, axis=0)
    return (
        index,
        condition,
        np.asarray([means[0], float(exact_both), *means[1:], edit / len(body)]),
    )


def recount(archive, records, records2, docs, refs, report):
    count = 0
    values = np.zeros((len(docs), 7, 6))
    visits = np.zeros(values.shape[:2], int)
    for row, label in zip(records, records2, strict=True):
        i, arm, val = restore(row, docs, refs, archive, label)
        j = g.TRIALS.index(arm)
        visits[i, j] += 1
        values[i, j] += val
        count += 1
    assert count == 13 * len(docs)
    assert np.all(visits == np.array([2, 2, 2, 1, 2, 2, 2]))
    values /= visits[:, :, None]
    drift = 0.0
    rng = np.random.default_rng(30270119)
    indices = {}
    for name in e.NAMES:
        seq = [j for j, d in enumerate(docs) if d["key"] == name]
        assert len(seq) == 64
        indices[name] = rng.choice(seq, (10000, len(seq)), replace=True)
    checked = 0
    for key in (*e.NAMES, "en", "zh", "all"):
        items = [v for k, v in indices.items() if key == "all" or k.startswith(key)]
        full = [
            j for j, d in enumerate(docs) if key == "all" or d["key"].startswith(key)
        ]
        table = values[full].mean(axis=0)
        for n, arm in enumerate(g.TRIALS):
            measure = report["summary"][key][arm]["all"]
            drift = max(
                drift,
                max(
                    abs(table[n, j] - measure["means"][k])
                    for j, k in enumerate(g.HEADS)
                ),
            )
            assert round(table[n, 0] * measure["answers"]) == measure["hits"]
            assert round(table[n, 1] * measure["views"]) == measure["pairs"]
        flat = np.concatenate(items, axis=1)
        simulated = np.empty((len(flat), 7, 6))
        for pos in range(0, len(flat), 100):
            simulated[pos : pos + 100] = values[flat[pos : pos + 100]].mean(axis=1)
        for i, j in combinations(range(7), 2):
            name = g.TRIALS[i] + "-" + g.TRIALS[j]
            for k, metric in enumerate(g.HEADS):
                q = np.sort(simulated[:, i, k] - simulated[:, j, k])

                def at(p):
                    left = int(p)
                    return q[left] + (p - left) * (q[left + 1] - q[left])

                scores = np.asarray(
                    [table[i, k] - table[j, k], at(0.025 * 9999), at(0.975 * 9999)]
                )
                drift = max(
                    drift,
                    float(
                        np.abs(scores - report["contrasts"][key][name][metric]).max()
                    ),
                )
                checked += 1
    assert checked == 882 and drift < 2e-11
    return dict(
        sessions=count, answers=count * 2, paired=checked, max_drift=float(drift)
    )


def decision(rep):
    stats = rep["contrasts"]
    main = rep["summary"]
    cost = rep["parameters"]
    compact = cost["pair"]["camera"] * 10 <= cost["table"]["camera"] * 7 and all(
        stats[tag]["pair-table"]["exact"][1] > -0.03 for tag in ("zh", "en")
    )
    assert rep["decision"]["compact"] == compact
    okay = []
    for arm in s.ARMS:
        compared = arm + "-region"
        diff = stats["zh"][compared]
        if diff["error"][2] >= 0 and diff["exact"][1] <= 0:
            continue
        if stats["all"][compared]["exact"][1] <= -0.02:
            continue
        if min(stats[k][compared]["exact"][0] for k in ("en", "zh")) < -0.03:
            continue
        if any(main[k][arm]["all"]["completed"] * 20 < 19 * 512 for k in ("en", "zh")):
            continue
        if any(
            stats[k][arm + "-" + arm + "_other"]["exact"][1] <= 0 for k in ("en", "zh")
        ):
            continue
        if arm == "table" or compact:
            okay.append(arm)
    choice = okay[0] if okay else None
    assert choice == rep["decision"]["selected"]
    return dict(compact=compact, selected=choice)


def main(pin):
    t, b = s.begin(
        "check", s.R / "verify.py", s.R / "grade.py", c.check(s.path("result"), pin)
    )
    report = s.read("result", pin)
    original, docs, answers = g.references(report["seal"])
    with ZipFile(s.file(original, e.ZIP)) as z:
        info = recount(
            z, s.rows(original, e.LOG), s.rows(report, g.GRADES), docs, answers, report
        )
    result = decision(report)
    s.finish("check", t, b, result=pin, verified=True, counts=info, accept=result)
    print(info, result, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
