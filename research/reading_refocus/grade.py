"""Pair all questions and presentations by article, including non-responses."""

from statistics import median
import sys
import numpy as np
from research.press_test import grade as g, seal as close
from . import study as s, seal
from .study import c

ALL = seal.write.ALL
SEED = 512243
PHOTOS = ("serif", "jpeg")
COMPARISONS = dict(
    candidate=("focus", "original"),
    first=("focus1", "original"),
    second=("focus2", "original"),
    aligned=("focus", "labels"),
    adjacent=("focus", "partner"),
    training=("labels", "original"),
    unrelated=("partner", "original"),
    labels_first=("labels1", "original"),
    labels_second=("labels2", "original"),
    aligned_first=("focus1", "labels1"),
    adjacent_first=("focus1", "partner1"),
    aligned_second=("focus2", "labels2"),
    adjacent_second=("focus2", "partner2"),
    hundred=("focus1", "ink"),
    old_ink=("original", "ink"),
)


def records(pin):
    closed = s.read("seal", pin)
    assert (
        closed["verified"]
        and closed["calls"] == 4032
        and closed["source"] == s.QUESTIONS
    )
    writes = seal.closed(closed["write"])
    assert closed["files"] == writes["files"]
    for k in writes["files"]:
        s.asset(writes, k)
    return writes, list(
        c.consume(s.W / "responses.gz", writes["files"]["responses.gz"])
    )


def history(q, release):
    old = q.read("result", release["decision"]["result"])
    checked = q.read("seal", old["seal"])
    assert checked["verified"] and checked["reservation"] == s.QUESTIONS
    compared, measured, data, pages, ledgers = close.originals(checked["write"])
    assert measured["reservation"] == s.QUESTIONS
    official = q.records(old, "grades.gz")
    cpu = {(r["question"], r["form"]): r for r in q.records(measured, "transfer.gz")}
    ref = {k: [v for v in official if v["arm"] == k] for k in old["summary"]}
    assert len(cpu) == 768
    for form in PHOTOS:
        assert g.public(ref["ink/" + form]) == old["summary"]["ink/" + form]
    return data, pages, cpu, ref


def score(q, release, rows):
    data, pages, cpu, ref = history(q, release)
    gold = q.records(data, "answers.gz")
    order = [(row["id"], item["id"]) for row in pages for item in row["questions"]]
    assert len(order) == 192 and len(set(order)) == 192
    calls = {}
    for r in rows:
        key = r["id"], r["question"], r["form"], r["arm"]
        assert key not in calls
        calls[key] = r
    counters = {}
    observations = {}
    for p, key in zip(pages, gold, strict=True):
        assert p["id"] == key["id"]
        for item, question in zip(p["questions"], key["questions"], strict=True):
            assert item["id"] == question["id"] and item["q"] == question["q"]
            for form in s.FORMS:
                for arm in ALL:
                    r = calls.pop((p["id"], item["id"], form, arm))
                    case = g.gloss(p["passage"], key["areas"][form], question, r)
                    name = arm + "/" + form
                    observations.setdefault(name, []).append(
                        dict(
                            case,
                            arm=name,
                            article=p["id"],
                            question=item["id"],
                            model=r["model"],
                            delivery=r["delivery"],
                        )
                    )
                    if arm == "original":
                        previous = cpu[item["id"], form]
                        tab = counters.setdefault(
                            form,
                            dict(sites=0, intervals=0, stops=0, pixels=0, addresses=0),
                        )
                        for k, field in (
                            ("sites", "source"),
                            ("intervals", "interval"),
                            ("stops", "stop"),
                            ("addresses", "boxes"),
                        ):
                            tab[k] += int(previous[field] != r[field])
                        tab["pixels"] += int(
                            any(
                                previous["hashes"].get(k) != r["hashes"].get(k)
                                for k in ("answer.png", "answer.eqg")
                            )
                        )
    assert not calls
    for form in s.FORMS:
        new = g.values(observations["original/" + form])
        saved = g.values(ref["transfer/" + form])
        counters[form].update(
            original_pairs=int(saved.sum()),
            gain_pairs=int((new > saved).sum()),
            loss_pairs=int((new < saved).sum()),
        )
    for form in PHOTOS:
        name = "ink/" + form
        observations[name] = ref[name]
    for seq in observations.values():
        assert [(x["article"], x["question"]) for x in seq] == order
    return observations, counters


def public(rows):
    r = g.public(rows)
    if "model" in rows[0]:
        completed = [v for v in rows if v["model"] is not None]
        times = {}
        for k in ("model", "delivery"):
            values = [v[k] for v in completed]
            times[k] = dict(
                n=len(values),
                total_s=sum(values),
                median_s=median(values) if values else None,
            )
        r["stage"] = times
    r["all_s"] = r["frame_s"] + r["read_s"]
    return r


def matrix(observed):
    both = {name: g.values(rows) for name, rows in observed.items()}
    timing = {
        name: np.asarray([r["seconds"] + r["frame"] for r in seq]).reshape(-1, 2).sum(1)
        for name, seq in observed.items()
    }
    for arm in (*ALL, "ink"):
        both[arm + "/four"] = both[arm + "/serif"] * both[arm + "/jpeg"]
    for arm in s.ARMS:
        for form in (*s.FORMS, "four"):
            both[arm + "/" + form] = 0.5 * (
                both[arm + "1/" + form] + both[arm + "2/" + form]
            )
    return both, timing


def compare(observed):
    success, cost = matrix(observed)
    n = len(next(iter(success.values())))
    sample = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, size=(10000, n))

    def interval(arr):
        return np.percentile(arr, [2.5, 97.5]).tolist()

    four = {arm: int(success[arm + "/four"].sum()) for arm in (*ALL, "ink")}
    comparisons = {}
    for key, (left, right) in COMPARISONS.items():
        measurements = {}
        for view in (*s.FORMS, "four"):
            a, b = left + "/" + view, right + "/" + view
            if a not in success or b not in success:
                continue
            delta = success[a] - success[b]
            item = dict(
                mean=float(delta.mean()),
                interval=interval(delta[sample].mean(1)),
                improved=int((delta > 0).sum()),
                worse=int((delta < 0).sum()),
            )
            if a in cost and b in cost:
                ta, tb = cost[a], cost[b]
                item["times"] = dict(
                    ratio=float(tb.sum() / ta.sum()),
                    interval=interval(tb[sample].sum(1) / ta[sample].sum(1)),
                )
            measurements[view] = item
        comparisons[key] = dict(left=left, right=right, values=measurements)
    return four, comparisons


def decision(comparisons):
    def lower(key, view):
        return comparisons[key]["values"][view]["interval"][0]

    gates = dict(
        mean=lower("candidate", "four") > 0,
        first=lower("first", "four") > 0,
        nonnegative=all(comparisons["first"]["values"][v]["mean"] >= 0 for v in PHOTOS),
        controlled=lower("first", "grid") > -0.03,
    )
    specific = {k: lower(k, "four") > 0 for k in ("aligned", "adjacent")}
    speed = {
        v: comparisons["hundred"]["values"][v]["times"]["interval"][0] > 100
        and lower("hundred", v) > -0.03
        for v in PHOTOS
    }
    return dict(
        gates=gates,
        offer=all(gates.values()),
        specific=specific,
        mechanism=all(specific.values()),
        faster=speed,
        hundred=all(speed.values()),
    )


def main(pin):
    t, b = s.begin("result", s.R / "grade.py", s.path("seal"), s.cmrc.s.R / "grade.py")
    release, rows = records(pin)
    with s.cmrc.edition() as q:
        observed, backend = score(q, release, rows)
    summary = {k: public(seq) for k, seq in observed.items()}
    four, comparisons = compare(observed)
    files = {
        "marks.gz": c.rows(
            s.W / "marks.gz", (o for seq in observed.values() for o in seq)
        )
    }
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        source=s.QUESTIONS,
        files=files,
        seed=SEED,
        summary=summary,
        backend=backend,
        four=four,
        paired=comparisons,
        decision=decision(comparisons),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
