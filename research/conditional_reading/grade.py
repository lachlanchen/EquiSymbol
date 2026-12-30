"""Open references only after the complete private archive has passed the seal."""

from collections import Counter, defaultdict
import sys

import numpy as np

from research.shared_turns import grade as old
from . import study as s, seal, emit as e
from .study import c

PREVIOUS = "b9159e0b63a85341af67584fa7746be23fd8be3fb79e6c883bd4f4970040aac7"
NATIVE = "115c3a40bcc1bafd8db69f3132919a049b9a9fb4b2582236e2e43ee1e2a37563"
COMPANION = "6dd8844cc76344f09562064cf6fd55b264f223a46240b62c0752bd42fc3aa628"
TABLE = "scores.gz"
N = 10000
FIRST = ("en", "zh", "coqa")
CHOICES = ("full", "packed")


def baselines():
    release = old.s.read("result", s.STUDY)
    assert (release["seal"], release["native"], release["companion"]) == (
        PREVIOUS,
        NATIVE,
        COMPANION,
    )
    for r in old.s.rows(release, old.TABLE):
        if r["panel"] in FIRST and r["label"] in ("shared", "tagged", "words"):
            yield r


def label(arm, policy, view):
    if policy in e.u.CLASSES:
        return policy
    if policy == "displaced":
        return arm + "_displaced"
    return arm if view in e.ORIGINAL or view == "archive" else arm + "_" + view


def annotations(docs):
    yield from baselines()
    _, pages, small, _, _, loc, images, answers, scorer = old.authenticate(
        PREVIOUS, NATIVE, COMPANION
    )
    assert (
        small["seal"]
        == "cb441255b45f5f7b1411e3125a2841e9d791457d77a3f65d829d3ce8cd5e2883"
    )
    qa = list(old.booklet(pages))
    for arm in e.ARMS:
        for policy, view in e.plans(arm):
            method = label(arm, policy, view)
            for r in seal.scan(docs[arm], policy, view):
                i, turn = r["i"], r["turn"]
                name = e.panel(view, r["scope"])
                link = dict(
                    route=r.get("route"),
                    signal=r.get("cumulative"),
                    active=bool(r.get("memory")),
                    history=bool(r.get("history")),
                    kind=r.get("kind"),
                    rejected=bool(r.get("reject")),
                    display=r.get("display"),
                )
                if view in e.previous.EXTRA:
                    z = answers[i]
                    assert z["domain"] == r["scope"] and r["source"] == i
                    if view == "archive":
                        assert images[loc[i], turn] == (r["media"], r["query"])
                    readable = old.admitted(r)
                    # A Joint refusal is visible as absence, with zero F1.
                    # A Motion rejection is itself an answer in the CoQA convention.
                    valid = readable and not (
                        link["route"] == "joint" and link["rejected"]
                    )
                    values = old.tm.metrics(
                        scorer.compute_turn_score(
                            z["id"], turn + 1, (r.get("text") or "") if valid else ""
                        ),
                        valid,
                    )
                    yield old.row(
                        view,
                        method,
                        i,
                        i,
                        turn,
                        domain=r["scope"],
                        usable=readable,
                        delivered=valid,
                        **link,
                        **values,
                    )
                else:
                    z = pages[i]
                    assert z["lang"] == name and r["query"] == c.digest(
                        z["questions"][turn]
                    )
                    assert r["source"] == (z["donor"] if view == "substitute" else i)
                    yield old.row(
                        name,
                        method,
                        z["group"],
                        i,
                        turn,
                        **link,
                        **old.exchange_scores(qa[i][turn], name, r),
                    )


def replicate(rows):
    groups = list(dict.fromkeys(r["group"] for r in rows))
    idx = {g: j for j, g in enumerate(groups)}
    point = np.array([idx[r["group"]] for r in rows])
    if "domain" in rows[0]:
        domains = {r["group"]: r["domain"] for r in rows}
        selected = old.link.sample(
            [domains[g] for g in groups], old.tm.GROUPS, s.SEED, N
        )
    else:
        selected = np.random.Generator(np.random.PCG64(s.SEED)).integers(
            len(groups), size=(N, len(groups))
        )
    weights = np.array(
        [np.bincount(r, minlength=len(groups)) for r in selected], dtype="f8"
    )
    count = weights @ np.bincount(point, minlength=len(groups))
    assert count.min() > 0
    return point, weights, count


def address(row):
    return row["i"], row["turn"], row["group"]


def interval(d):
    return np.percentile(d, [2.5, 97.5], method="linear").tolist()


def pairs(name):
    for current in CHOICES:
        for rival in (*e.u.CLASSES, "shared", "tagged", "displaced", "reference"):
            yield current, rival if rival != "displaced" else current + "_displaced"
        if name == "coqa":
            yield current, "words"
        else:
            yield current, current + "_substitute"
            yield current, current + "_jpeg"
    yield "packed", "full"


def estimates(panel, rows):
    entries = {k: sorted(v, key=address) for k, v in rows.items()}
    first = entries["full"]
    idx, weights, size = replicate(first)
    centers = {}
    reps = {}
    entries["reference"] = entries["motion" if panel == "coqa" else "joint"]
    expected = list(map(address, first))
    assert len(expected) == len(set(expected))
    for name, group in entries.items():
        assert list(map(address, group)) == expected
        vals = np.array([r["f1"] for r in group])
        centers[name] = vals
        reps[name] = (
            weights @ np.bincount(idx, weights=vals, minlength=weights.shape[1])
        ) / size
    stats = {}
    distributions = {}
    for lhs, rhs in pairs(panel):
        key = lhs + "-" + rhs
        sample = reps[lhs] - reps[rhs]
        changes = centers[lhs] - centers[rhs]
        stats[key] = dict(
            delta=float(changes.mean()),
            gain=int((changes > 0).sum()),
            loss=int((changes < 0).sum()),
            interval=interval(sample),
            n=len(changes),
        )
        distributions[key] = sample
    return stats, distributions


def routing(panel, rows):
    role = "motion" if panel in ("coqa", "archive") else "joint"
    assigned = [r for r in rows if r["route"] is not None]
    entered = [r for r in assigned if r["route"] == role]
    lost = [r for r in assigned if r["route"] != role]
    domains = {r.get("domain", panel) for r in rows}
    names = {
        k: dict(
            count=sum(r.get("domain", panel) == k for r in rows),
            matched=sum(r.get("domain", panel) == k for r in entered),
            wrong=sum(r.get("domain", panel) == k for r in lost),
        )
        for k in sorted(domains)
    }
    return dict(
        n=len(rows),
        assigned=len(assigned),
        correct=len(entered),
        wrong=len(lost),
        joint=sum(r["route"] == "joint" for r in assigned),
        motion=sum(r["route"] == "motion" for r in assigned),
        by_domain=names,
        matched=old.summary(entered),
        missed=old.summary(lost),
        delivered=sum(bool(r["delivered"]) for r in rows)
        if "delivered" in rows[0]
        else None,
    )


def compare(records):
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        groups[r["panel"]][r["label"]].append(r)
    paired = {}
    draws = {}
    scores = {}
    roles = {}
    for name, methods in groups.items():
        scores[name] = {k: old.describe(v) for k, v in methods.items()}
        roles[name] = {
            k: routing(name, v) for k, v in methods.items() if "route" in v[0]
        }
        if name in FIRST:
            paired[name], draws[name] = estimates(name, methods)
    pooled = {}
    for k in sorted(set.intersection(*(set(draws[p]) for p in FIRST))):
        value = np.mean([draws[p][k] for p in FIRST], axis=0)
        pooled[k] = dict(
            delta=old.mean([paired[p][k]["delta"] for p in FIRST]),
            interval=interval(value),
        )
    # A constant provenance choice on all original questions is also a
    # legitimate deployment choice. Its F1 is in the paired table.
    allq = [r for name in FIRST for r in groups[name]["full"]]
    labels = Counter("motion" if r["panel"] == "coqa" else "joint" for r in allq)
    roles["constant"] = dict(
        credits=max(labels.values()),
        labels=dict(labels),
        n=len(allq),
        equal_collections=2 / 3,
        selected=sum(roles[k]["full"]["correct"] for k in FIRST),
    )
    return scores, paired, pooled, roles


def gate(scores, paired, pooled, prop, ratio):
    def lower(lang, name, control):
        return paired[lang][name + "-" + control]["interval"][0]

    def change(arm, control):
        return pooled[arm + "-" + control]["interval"][0] > 0

    tests = {}
    signal = {}
    for arm in CHOICES:
        flags = dict(
            provenance=prop, shared=change(arm, "shared"), tagged=change(arm, "tagged")
        )
        for label in FIRST:
            row = scores[label][arm]["all"]
            flags[label + "_usable"] = row["usable"] >= 0.95 * row["n"]
            flags[label + "_score"] = row["f1"] > (0.55 if label == "zh" else 0.40)
            flags[label + "_retain"] = lower(label, arm, "reference") > -0.03
            if label == "coqa":
                flags["words"] = lower(label, arm, "words") > -0.03
            else:
                flags[label + "_cohort"] = (
                    row["groups"] >= 32 and min(row["answers"], row["negatives"]) >= 24
                )
                flags[label + "_sensitive"] = lower(label, arm, arm + "_substitute") > 0
                flags[label + "_recall"] = (row["recall"] or 0.0) >= 0.4
        tests[arm] = flags
        signal[arm] = change(arm, arm + "_displaced")
    compact = ratio <= 0.25 and all(
        lower(label, "packed", "full") > -0.01 for label in FIRST
    )
    eligible = [arm for arm in CHOICES if all(tests[arm].values())]
    preferred = (
        "packed"
        if compact and "packed" in eligible
        else "full"
        if "full" in eligible
        else "packed"
        if eligible
        else None
    )
    return dict(
        checks=tests,
        signal=signal,
        eligible=eligible,
        compact=compact,
        preferred=preferred,
    )


def main(pin):
    assert __debug__
    t, b = s.begin(
        "result",
        s.path("seal"),
        s.R / "seal.py",
        s.R / "grade.py",
        s.R / "emit.py",
        old.s.path("result"),
        old.s.R / "grade.py",
        old.s.R / "seal.py",
        old.s.R / "roster.py",
        old.tm.s.R / "grade.py",
        old.tm.s.R / "link.py",
        old.tm.s.R / "census.py",
        old.t.R / "score.py",
        old.s.old.R / "reserve.py",
        old.tm.s.path("check"),
        old.t.path("check"),
        c.check(old.tm.d.DEV, old.tm.d.d.DEV),
        c.check(old.tm.d.SCORER, old.tm.d.PIN),
    )
    joint = s.read("seal", pin)
    assert joint["verified"]
    docs = seal.sources(joint["runs"])
    c.verify(old.src.q.SRCS)
    b.update(old.src.q.SRCS)
    data = list(annotations(docs))
    metrics, stats, allthree, activation = compare(data)
    pack = s.read("pack", docs["full"]["pack"])
    outcome = gate(metrics, stats, allthree, joint["verified"], pack["bytes"]["ratio"])
    print(outcome, flush=True)
    assert all(
        metrics[k]["full"]["all"]["n"] == n
        for k, n in zip(old.PANELS, [1244, 1152, 7983, 400], strict=True)
    )
    # A repeat after the archived-photo label correction has to preserve every
    # original per-question score as well as the decision and the paired limits.
    if (s.W / TABLE).exists():
        first = s.path("first-result")
        pin0 = "1de6c0dd2221f1063a22505d6a760128b813bb53eced898be398250843bfbb3c"
        prior = c.read(first, pin0)
        b[str(first)] = pin0
        assert pin == prior["seal"]
        files = prior["files"]
        for previous, current in zip(s.rows(prior, TABLE), data, strict=True):
            assert previous == c.orjson.loads(c.orjson.dumps(current))
        for key, value in (
            ("decision", outcome),
            ("scores", metrics),
            ("pairs", stats),
            ("pooled", allthree),
        ):
            assert prior[key] == c.orjson.loads(c.orjson.dumps(value))
        for k in set(activation) - {"archive"}:
            assert prior["selection"][k] == c.orjson.loads(
                c.orjson.dumps(activation[k])
            )
    else:
        files = {TABLE: c.rows(s.W / TABLE, data)}
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        decision=outcome,
        scores=metrics,
        pairs=stats,
        pooled=allthree,
        selection=activation,
        seed=s.SEED,
        draws=N,
        files=files,
        n=len(data),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
