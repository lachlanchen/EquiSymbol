"""Recount the fixed library test from original title addresses and raw optical readback."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np
from radial.stream_scroll import Address
from research import score_ilm_library as grade, read_ilm_library as observed
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

CHECK = observed.BASE / "recount.json"


def verify(rows, report, sub):
    assert len(rows) == len(sub) * 256
    assert report["requests"] == len(rows) and report["families"] == 256
    u = np.arange(len(rows)) // len(sub)
    assert all(r["family"] == j for j, r in zip(u, rows, strict=True))
    assert all(r["uid"] % 4 in sub for r in rows)
    for arm, col in report["totals"].items():
        matrix = np.array([r["grades"][arm]["main"] for r in rows]).reshape(256, len(sub))
        assert col["families_all"] == matrix.all(1).sum() and col["families_any"] == matrix.any(1).sum()
        for name in rows[0]["grades"][arm]:
            assert sum(r["grades"][arm][name] for r in rows) == col[name]
        if arm in rows[0]["actual"]:
            for k in ("status", "stop"):
                assert (
                    Counter(r["actual"][arm][k] for r in rows)
                    == col["statuses" if k == "status" else "stops"]
                )
    draw = np.random.Generator(np.random.PCG64(8125234)).integers(0, 256, (10000, 256))
    for key, test in report["comparisons"].items():
        field, baseline = key.split("_", 1)
        z = np.array(
            [int(r["grades"]["selected"][field]) - int(r["grades"][baseline][field]) for r in rows],
            dtype=np.int32,
        )
        assert test["positive"] == sum(z > 0) and test["negative"] == sum(z < 0)
        for k, v in (("first_gain", 1), ("first_loss", -1)):
            assert test[k] == next((r["uid"] for i, r in enumerate(rows) if z[i] == v), None)
        a = z.reshape(256, len(sub)).sum(1)[draw].sum(1) / len(z)
        assert (
            test["delta"] == float(z.mean()) and list(np.percentile(a, [2.5, 97.5])) == test["interval"]
        )
    return len(report["comparisons"])


def diagnose(label, data, total):
    s = label[0]
    head = s["head"]
    total["head_cells_" + str(len(head))] += 1
    word = data["reader"]["raw"]
    typed = data["unique"]["raw"]
    drawn = {j for j, _ in data["reader"]["confidence"]}
    for key, raw in [("interpreted", word), ("unique", typed)]:
        if head in raw:
            ptr = raw.index(head)
            total[key + "_present"] += 1
            total[key + ("_generated" if ptr in drawn else "_lifted")] += 1
    if word:
        total["first_generated" if 0 in drawn else "first_lifted"] += 1
        total["starts_head"] += int(word.startswith(head))
        total["begins_before_missing_name"] += int(head not in word and 0 in drawn)
    total["no_name_but_two_pictures_and_tone"] += int(
        head not in word
        and len(data["reader"]["images"]) == 2
        and bool(
            set(grade.art.former.earlier.fields(word))
            & set(grade.art.former.earlier.fields(s["pronunciation"]))
        )
    )


def main(pin):
    start = perf_counter()
    root = cpu()
    if CHECK.exists() or not __debug__ or sha(grade.RESULT) != pin:
        raise ValueError("Need unmodified results")
    report = read(grade.RESULT)
    assert all(sha(k) == v for k, v in report["code"].items())
    rows = list(load_rows(grade.GRADES, report["grades"]))
    assert len(rows) == 1024 and [x["uid"] for x in rows] == list(range(1024))
    counts = verify(rows, report["overall"], (0, 1, 2, 3))
    for i, language in enumerate(("en", "zh")):
        counts += verify(
            [r for r in rows if r["language"] == language],
            report["language"][language],
            (2 * i, 2 * i + 1),
        )
    reg, visits, readings = observed.verified(report["interpreter"])
    packets = iter(load_rows(observed.READ, readings["readings"]))
    labels = grade.art.former.sources()
    _, questions, sheets = grade.art.plan.books.projections(grade.art.plan.transfer.SHEETS)
    headers = {r["example"]: r["article"] for r in sheets if r["layout"] == "intact"}
    original = grade.art.plan.Sources()
    masks = Counter()
    titles = Counter()
    tally = Counter()
    for i, (r, v, q) in enumerate(zip(rows, visits, questions, strict=True)):
        s, page, _ = labels[i // 4]
        assert r["reverse"] == i % 2 and r["language"] == ("en", "zh")[i % 4 // 2]
        piece = v["reference"]
        addr, errors = Address.receive(bytes.fromhex(piece["address"]))
        assert not any(errors)
        prompt = original.paper(q["question"])
        assert (piece["left"], piece["right"]) == (addr.left, addr.right)
        assert addr.cells(prompt).fingerprint == piece["title"] and prompt.fingerprint == v["question"]
        fields = v["visit"]["fields"]
        assert fields == [q["question"][addr.left : addr.right], "entry"]
        if v["visit"]["record"] == s["record"]:
            tally["same_entry"] += 1
            assert original.recall(headers[i]).fingerprint == v["visit"]["source"]
        elif len(fields[0]) == 1:
            tally["wrong_one"] += 1
        else:
            tally["wrong_long"] += 1
        for arm, j in (("selected", i), ("exchanged", (i + 4) % 1024)):
            z = next(packets)
            assert z["uid"] == i and z["arm"] == arm and z["source_id"] == j
            assert z["article"] == visits[j]["visit"]["source"]
            assert z["question"] == prompt.fingerprint
            if arm == "selected":
                diagnose((s, page, None), z, titles)
            for option in ("reader", "unique"):
                a = z[option]
                assert r["actual"][arm] == dict(stop=a["stop"], hash=a["hash"], status=z["status"])
                vals = r["grades"][arm if option == "reader" else arm + "_unique"]
                index = s["order"][::-1] if i % 2 else s["order"]
                pair = [s["images"][k] for k in index]
                surface = a["raw"]
                good = a["valid"]
                record = visits[j]["visit"]["record"] == s["record"]
                assert vals["entry"] == record
                earlier = grade.art.former.earlier
                ok = dict(
                    name=good and s["head"] in surface,
                    tone=good
                    and not set(earlier.fields(s["pronunciation"])).isdisjoint(earlier.fields(surface)),
                    pictures=pair == a["images"] and earlier.INVALID.search(surface) is None,
                    ended=a["stop"] == "eos",
                    valid=good,
                )
                assert all(vals[k] == v for k, v in ok.items())
                assert vals["literal"] == all(ok.values())
                main = record and all(ok.values())
                assert vals["main"] == main and vals["grounded"] == (
                    main and bool(earlier.citations(page, surface))
                )
                tally["answer_grades"] += 1
                if arm == "selected" and option == "reader":
                    missing = sorted(k for k, y in dict(**ok, entry=record).items() if not y)
                    masks["+".join(missing) or "complete"] += 1
    assert next(packets, None) is None
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 1800
    write(
        CHECK,
        dict(
            result=pin,
            code=sha("research/recount_ilm_library.py"),
            intervals=counts,
            observed=tally,
            titles=titles,
            missing=masks,
            cost=cost,
        ),
    )
    print(sha(CHECK), masks, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
