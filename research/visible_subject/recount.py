"""Independently count exact answers from source rectangles, transmitted ink and order."""

from collections import Counter, defaultdict
from zipfile import ZipFile
import sys
import numpy as np
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import volume
from . import study as s, audit
from .study import c


def read(z, key):
    raw = z.read(key + ".eqg")
    assert c.digest(raw) == key
    out = Carrier.receive(lexicon(), raw)
    assert out.corrections == 0
    return out


def verify_arms(z, ref, row, correct, grade):
    table = {item["name"]: item for item in row["pages"]}
    result = {}
    assert set(grade["grades"]) == set(s.PROBES)
    for mode, d in row["arms"].items():
        name = d["name"]
        event = table[name]
        assert (name is None) == (event["packet"] is None)
        if name is not None:
            packet = read(z, event["packet"])
            assert "".join(packet.characters) == name and len(name) == 1
        opened = event["status"] == "opened"
        assert opened == (event["reply"] is not None)
        if opened:
            response = event["reply"]
            data = read(z, response["payload"])
            marks = [g.digest for g in data.ink.cells]
            assert marks == response["marks"] and response["stop"] == "stop"
        else:
            marks = []
        good = name == ref["title"]
        sequence = list(reversed(correct)) if ref["reverse"] else list(correct)
        exact = ref["present"] and good and bool(marks) and sequence == marks
        missing = (not ref["present"]) and good and event["status"] == "missing"
        q = grade["grades"][mode]
        assert (good, exact, missing, bool(marks), opened) == (
            q["name"],
            q["complete"],
            q["named_decline"],
            q["illustrated"],
            q["opening"],
        )
        if mode != "closed" and ref["present"]:
            assert q["withdrawal"] == (
                "none" if not opened else "withdrawn" if good else "retained"
            )
        result[mode] = int(good), int(exact), int(missing), int(bool(marks))
    return result


def intervals(panel, expected, labels, reps):
    # Use indexed samples rather than the production frequency matrix.
    groups = sorted(set(labels))
    rows = []
    for k in groups:
        block = [x for x, i in zip(panel, labels, strict=True) if i == k]
        rows.append(np.mean(block, axis=0))
    x = np.array(rows)
    rng = np.random.Generator(np.random.PCG64(1200422))
    idx = rng.integers(len(x), size=(reps, len(x)))
    joint = s.PROBES.index("joint")
    keys = [
        "present_name",
        "present_answers",
        "missing_name",
        "missing_named_decline",
        "missing_illustrations",
        "both_languages",
        "all_missing",
        "perfect",
    ]
    n = 0
    for j, method in enumerate(s.PROBES):
        for k, key in enumerate(keys):
            out = expected["arms"][method][key]
            delta = x[:, joint, k] - x[:, j, k]
            assert (np.sum(delta > 0), np.sum(delta < 0)) == (
                out["gains"],
                out["losses"],
            )
            actual = np.concatenate(
                (
                    [x[:, j, k].mean(), delta.mean()],
                    np.percentile(x[idx, j, k].mean(1), [2.5, 97.5]),
                    np.percentile(delta[idx].mean(1), [2.5, 97.5]),
                )
            )
            reported = np.array(
                [out["rate"], out["joint_minus"], *out["interval"], *out["contrast"]]
            )
            np.testing.assert_allclose(actual, reported, rtol=0, atol=2e-14)
            n += 2
    return n


def main(pin):
    start = s.begin("recount")
    root, bound = s.load("result", pin)
    bound.update(c.pins([s.R / "recount.py"]))
    seal, _ = s.load("verified", root["verification"])
    release, _ = s.load("answers", seal["answers"])
    source, _ = s.load("sources", release["source"])
    responses, _, pictures = audit.files(release)
    q = {r["id"]: r for r in c.consume(responses, release["files"][responses.name])}
    items = list(
        c.consume(
            s.FRAMES / "references.jsonl.gz", source["files"]["references.jsonl.gz"]
        )
    )
    grades = {
        r["id"]: r
        for r in c.consume(s.POST / "grades.jsonl.gz", root["files"]["grades.jsonl.gz"])
    }
    assert (
        q.keys() == grades.keys() == {x["id"] for x in items}
        and len(q) == len(items) == root["questions"]
    )
    groups = defaultdict(list)
    history = {}
    directions = Counter()
    errors = defaultdict(dict)
    with volume.library() as book, ZipFile(pictures) as z:
        for ref in items:
            row = q[ref["id"]]
            key = ref["title"]
            if key not in history:
                page = book.lookup(key)
                if page is not None and page.head == key and volume.pictures(page):
                    table, _ = volume.table(book, page)
                    entries = {slot.field: slot.ink.digest for slot in table.rows}
                    history[key] = [entries[k] for k in volume.STAGES if k in entries]
                    assert len(history[key]) >= 3
                else:
                    history[key] = []
            assert bool(history[key]) == ref["present"]
            results = verify_arms(z, ref, row, history[key], grades[ref["id"]])
            groups[ref["ordinal"]].append((ref["present"], results))
            flag = "present" if ref["present"] else "missing"
            directions[flag + "_correct"] += int(
                ref["reverse"] == row["direction"]["reverse"]
            )
            for mode, (right, exact, declined, illustrated) in results.items():
                code = (
                    (
                        ("wrong_name" if not right else "wrong_sequence")
                        if not exact
                        else "complete"
                    )
                    if ref["present"]
                    else (
                        "declined_right"
                        if declined
                        else "illustrated_wrong"
                        if illustrated
                        else "other_decline"
                    )
                )
                errors[mode][code] = errors[mode].get(code, 0) + 1
    assert len(groups) == root["pairs"] and len(history) == 2 * len(groups)
    panel = []
    summary = list(
        c.consume(s.POST / "pairs.jsonl.gz", root["files"]["pairs.jsonl.gz"])
    )
    assert len(summary) == len(groups)
    for i in range(len(groups)):
        routes = []
        for mode in s.PROBES:
            indices = sum((np.array(r[mode], int) for a, r in groups[i] if a))
            rest = sum((np.array(r[mode], int) for a, r in groups[i] if not a))
            p = indices[1] == 4
            m = rest[2] == 4
            row = [
                indices[0] / 4,
                indices[1] / 4,
                rest[0] / 4,
                rest[2] / 4,
                rest[3] / 4,
                int(p),
                int(m),
                int(p and m),
            ]
            assert (
                summary[i]["values"][mode]["perfect"] == row[-1]
                and summary[i]["ordinal"] == i
            )
            routes.append(row)
        panel.append(routes)
    n = intervals(panel, root["paired"], list(range(len(panel))), root["draws"])
    n += intervals(
        panel, root["wording"], [i % 16 for i in range(len(panel))], root["draws"]
    )
    s.publish(
        "recount",
        start,
        bound,
        result=pin,
        questions=len(q),
        headings=len(history),
        intervals=n,
        arm_observations=len(q) * len(s.PROBES),
        failures=dict(errors),
        directions=directions,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
