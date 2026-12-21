"""Decompose errors in the frozen five-field study. Descriptive analysis only."""

from collections import Counter, defaultdict
import sys
from . import study as s, seal, amounts, grade as g
from .study import c
from equisymbol.visual_dialogue import amount_lens as m


def explain(gold, item, grade, seen):
    status, key = gold["status"], gold["target"]
    value = item["value"]
    if status == "absent":
        return "right_missing" if grade["exact"] else "spurious"
    if status != "present":
        return "unresolved_label"
    if grade["exact"]:
        return "right_here" if grade["location"] else "right_elsewhere"
    if not grade["available"]:
        return "no_proposal"
    if not grade["location"]:
        if grade["absence_output"]:
            return "declined"
        return "other_role" if value in seen else "wrong_site"
    if grade["digits"]:
        return "punctuation"
    if not value:
        return "empty_pen"
    if len(g.digits(key)) != len(g.digits(value)):
        return "digit_length"
    return "digit_substitution"


def tally(rows, data, arms):
    by = {name: defaultdict(Counter) for name in arms}
    overlap = Counter()
    broad = Counter()
    for rec, (out, ann) in zip(data, rows, strict=True):
        labels = amounts.label(ann)
        methods = rec["arms"]
        assert out["rgb"] == rec["rgb"]
        for name in arms:
            r = out["arms"][name]
            assert g.scores(labels, name, r) == methods[name]
            guesses = [m.decode(path) for path in r["paths"]]
            modes = [(k, f["value"]) for k, f in enumerate(r["fields"]) if f["site"]]
            assert all(
                v == (guesses[r["fields"][k]["site"] - 1] or None) for k, v in modes
            )
            for k, (target, item, grade) in enumerate(
                zip(labels["values"], r["fields"], methods[name]["fields"], strict=True)
            ):
                seen = {
                    d["target"]
                    for j, d in enumerate(labels["values"])
                    if j != k and d["status"] == "present"
                }
                cause = explain(target, item, grade, seen)
                cells = [
                    by[name][key]
                    for key in (
                        "all",
                        m.NAMES[k],
                        "duplicate" if rec["duplicate"] else "distinct",
                    )
                ]
                for cell in cells:
                    cell[cause] += 1
                    cell["fields"] += 1
                if target["status"] != "present":
                    continue
                boxes = [
                    labels["candidates"][i]["box"]
                    for i in target["ids"]
                    if labels["candidates"][i]["box"]
                ]
                idx = [
                    i
                    for i, b in enumerate(r["boxes"])
                    if any(g.iou(b, u) >= 0.5 for u in boxes)
                ]
                assert bool(idx) == grade["available"]
                read = any(guesses[i] == target["target"] for i in idx)
                for cell in cells:
                    cell["printed"] += 1
                    cell["recoverable_from_grounded_proposal"] += int(read)
                    cell["recoverable_misses"] += int(read and not grade["exact"])
                    cell["permissive_ceiling"] += int(target["target"] in guesses)
        for k, stat in enumerate(rec["statuses"]):
            for baseline in g.BASES:
                left, right = [
                    methods[n]["fields"][k]["exact"] for n in ("joint", baseline)
                ]
                label = (
                    ("both" if left else "neither")
                    if left == right
                    else ("joint" if left else "comparison")
                )
                broad[(baseline, stat, label)] += 1
            if stat == "present":
                pattern = "".join(
                    "1" if methods[n]["fields"][k]["exact"] else "0"
                    for n in ("joint", "independent", "form", "questions")
                )
                overlap[pattern] += 1
    for name in arms:
        assert by[name]["all"]["fields"] == 500
    return dict(
        errors=by,
        patterns_in_joint_independent_form_questions_order=overlap,
        joint_pairs={"/".join(k): v for k, v in broad.items()},
    )


def main(grade, recount):
    start, b = s.begin("diagnosis")
    result, br = s.linked("grade", grade)
    check, bc = s.linked("recount", recount)
    assert check["verified"] and bc[str(s.address("grade"))] == grade
    _, releases, bf = seal.closed(result["closure"])
    history = list(c.consume(s.W / "grades.jsonl.gz", result["ledger"]))
    compact = iter(releases["small"])
    report = {}
    for split in s.FOLDS:
        rows = [r for r in history if r["split"] == split]
        assert len(rows) == 100
        report[split] = tally(
            ((next(compact), ann) for ann in s.annotations(split)),
            rows,
            g.emit.METHODS["small"],
        )
    assert next(compact, None) is None
    s.finish("diagnosis", start, b | br | bc | bf, splits=report)


if __name__ == "__main__":
    main(*sys.argv[1:])
