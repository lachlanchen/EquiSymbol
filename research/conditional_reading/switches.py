"""Reconstruct all attainable responses to the clean trajectories, without inference."""

from collections import Counter
from io import BytesIO
from itertools import product
from math import fsum, isclose
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from . import grade as g, emit as e, seal, study as s
from .study import c

old = seal.earlier
u = e.u.t
PLAN = "760c1273822a286b906ad05123bb519096743413ccf98951786286e8036f9809"
FILE = "paths.gz"


def solve(values):
    zero = one = 0.0
    for j, a, m in reversed(values):
        take = j + zero
        zero, one = max(take, a + one), max(take, m + one)
    return zero


def exhaust(values):
    def evaluate(path):
        return fsum(
            v[int(path[k]) * (1 + int(k > 0 and path[k - 1]))]
            for k, v in enumerate(values)
        )

    return max(evaluate(a) for a in product((False, True), repeat=len(values)))


def packet(record, read, image, register, bank):
    # Reconstruct the neutral response directly from the full trajectory.
    # Local window scores are unshifted. There is no model call.
    plan = u.ws.m.windows(record["n"], record["context"])
    values = []
    for head, points in record["views"]:
        values.append(
            (
                np.frombuffer(read(head), "<f4"),
                np.frombuffer(read(points), "<f4").reshape(-1, 4),
            )
        )
    result = u.decision(plan, values, None)
    posterior = np.frombuffer(read(record["trace"]), "<f8").reshape(2, -1)[0]
    assert np.array_equal(posterior, result.location)
    i, j, word = result.left, result.right, result.word
    if word is not None:
        body = u.Carrier.receive(u.lexicon(), read(bank[word])).ink
        original = body
        boxes = None
    else:
        cut = np.frombuffer(read(record["optical"]), "<i4").reshape(-1, 6)[i:j]
        boxes = cut[:, :4].tolist()
        original = old.Folio(
            tuple(old.Glyph.from_image(image.crop(box)) for box in boxes)
        )
        body = old.Folio(
            tuple(
                register[k] if k >= 0 else x
                for x, k in zip(original.cells, cut[:, 4], strict=True)
            )
        )
    ink = u.Carrier.make(u.lexicon(), body)
    source = u.Carrier.make(u.lexicon(), original)
    assert not ink.corrections and not source.corrections
    return dict(
        text=None if ink.unidentified else "".join(ink.characters),
        word=word,
        boxes=boxes,
        start=i,
        stop=j,
        display=c.digest(ink.payload),
        original=c.digest(source.payload),
        probability=result.probability,
        reject=word == s.UNKNOWN,
        failure=None,
    )


def identity(r):
    return old.match(
        r,
        (
            "start",
            "stop",
            "boxes",
            "word",
            "original",
            "display",
            "text",
            "reject",
            "failure",
        ),
    )


def close(x, y):
    assert isclose(x, y, abs_tol=2e-12, rel_tol=1e-11), (x, y)


def reduction(actual, fixed, candidate, read, audit):
    """Require exact headers, every address, focus and output. Bound mass drift by the stored logits."""
    from math import expm1

    dx = 0.0
    dy = 0.0
    for item, control in zip(actual["views"], fixed["views"], strict=True):
        if len(item) == 5:
            # Joint stores the local winner, log mass, log strength and two
            # language coordinates directly. Only the two middle scores enter.
            assert (
                len(control) == 5 and item[0] == control[0] and item[3:] == control[3:]
            )
            mass, strength = [
                abs(float(x) - float(y))
                for x, y in zip(item[1:3], control[1:3], strict=True)
            ]
            assert max(mass, strength) <= 2.0**-18
            dx = max(dx, strength)
            dy = max(dy, strength + mass)
            audit["changed_floats"] += int(mass > 0) + int(strength > 0)
            audit["joint_windows"] += 1
            continue
        (h, a), (k, b) = item, control
        assert h == k
        if a == b:
            continue
        x = np.frombuffer(read(a), "<f4").reshape(-1, 4)
        y = np.frombuffer(read(b), "<f4").reshape(-1, 4)
        assert x.shape == y.shape and np.array_equal(x[:, ::3], y[:, ::3])
        gap = np.abs(x[:, 1:3].astype(float) - y[:, 1:3])
        # Same two columns and limit as turn_memory.seal.common_scores.
        assert np.all(gap <= 2.0**-18)
        dx = max(dx, float(gap[:, 0].max()))
        dy = max(dy, float(gap[:, 1].max()))
        audit["changed_floats"] += int(np.count_nonzero(gap))
    p = actual["probability"]
    q = candidate["probability"]
    # The chosen numerator and its normalizer can each move by at most
    # the corresponding maximum logit gap. exp(min(log p, 0)) is clipped.
    gap = abs(p - q)
    close_enough = isclose(p, q, abs_tol=2e-12, rel_tol=1e-11)
    if not close_enough:
        assert dx + dy > 0 and gap <= min(p, q) * expm1(dx + dy) + 2e-12
    audit["beyond_original_tolerance"] += int(not close_enough)
    audit["compared"] += 1
    audit["largest_logit_gap"] = max(audit["largest_logit_gap"], dx, dy)
    audit["largest_probability_gap"] = max(audit["largest_probability_gap"], gap)
    audit["changed_probabilities"] += int(gap > 0)
    audit["changed_score_rows"] += int(dx + dy > 0)


def points(atom, question, group, i, j, answers, scorer):
    if group == "coqa":
        okay = g.old.admitted(atom)
        return g.old.tm.metrics(
            scorer.compute_turn_score(answers[i]["id"], j + 1, atom.get("text") or ""),
            okay,
        )["f1"]
    return g.old.exchange_scores(question, group, atom)["f1"]


def reconstruct(result, doc, info):
    _, pages, _, _, _, _, _, answers, scorer = g.old.authenticate(
        g.PREVIOUS, g.NATIVE, g.COMPANION
    )
    qas = list(g.old.booklet(pages))
    targets = {
        (r["panel"], r["label"], r["i"], r["turn"]): r["f1"]
        for r in s.rows(result, g.TABLE)
        if r["label"] in ("full", "full_displaced", "motion", "joint")
        and r["panel"] in g.FIRST
    }
    _, reg, _ = seal.material()
    verify = ("joint", "motion", "input", "displaced")
    bank = doc["parameters"]["bank"]
    with ZipFile(s.file(doc, doc["stage"] + "/packets.zip")) as archive:

        def read(k):
            raw = archive.read(k)
            assert c.digest(raw) == k
            return raw

        for mode in e.ORIGINAL:
            readers = {k: iter(seal.scan(doc, k, mode)) for k in verify}
            for i, _, scope, linked, paper, queries in e.previous.cases(e.ROSTER, mode):
                group = e.panel(mode, scope)
                if paper is not None:
                    with Image.open(BytesIO(paper)) as pg:
                        image = pg.convert("RGBA")
                previous = {k: False for k in verify}
                for turn in range(len(queries)):
                    case = {k: next(it) for k, it in readers.items()}
                    j, m = case["joint"], case["motion"]
                    for line in case.values():
                        assert (line["i"], line["turn"], line["failure"]) == (
                            i,
                            turn,
                            j["failure"],
                        )
                    split = not linked or turn == 0 or bool(j["failure"])
                    if split:
                        previous = {k: False for k in verify}
                    label = None if group == "coqa" else qas[i][turn]
                    if not j["failure"]:
                        neutral = packet(m, read, image, reg, bank)
                        new = points(neutral, label, group, i, turn, answers, scorer)
                    else:
                        neutral = None
                        new = 0.0
                    fixed = {
                        k: targets.pop((group, k, i, turn))
                        for k in ("joint", "motion", "full", "full_displaced")
                    }
                    entries = {}
                    for policy, record in case.items():
                        active = record.get("route") == "motion"
                        came = active and not previous[policy]
                        reference = (
                            "full"
                            if policy == "input"
                            else "full_displaced"
                            if policy == "displaced"
                            else policy
                        )
                        from_selected = fixed["motion"] if active else fixed["joint"]
                        predicted = new if came else from_selected
                        if not j["failure"]:
                            example = neutral if came else m if active else j
                            assert identity(record) == identity(example)
                            reduction(record, m if active else j, example, read, info)
                            assert record["memory"] == (active and previous[policy])
                            info[
                                policy
                                + (
                                    "_entry"
                                    if came
                                    else "_continued"
                                    if active
                                    else "_quote"
                                )
                            ] += 1
                            if active:
                                a = np.frombuffer(read(m["trace"]), "<f8").reshape(
                                    2, -1
                                )[0]
                                b = np.frombuffer(read(record["trace"]), "<f8").reshape(
                                    2, -1
                                )[0]
                                assert np.array_equal(a, b)
                                info["posterior"] += 1
                        close(fixed[reference], predicted)
                        if policy in ("input", "displaced"):
                            entries[policy] = dict(
                                motion=active, entry=came, value=fixed[reference]
                            )
                        previous[policy] = active
                    info["turns"] += 1
                    yield dict(
                        panel=group,
                        i=i,
                        turn=turn,
                        break_at=split or turn == 0,
                        failure=j["failure"] is not None,
                        joint=fixed["joint"],
                        motion=fixed["motion"],
                        neutral=new,
                        neutral_ink=neutral["display"] if neutral else None,
                        **entries,
                    )
            for r in readers.values():
                assert next(r, None) is None
    assert not targets and info["turns"] == 1244 + 1152 + 7983


def segments(rows):
    run = []
    for row in rows:
        if row["break_at"] or row["failure"]:
            if run:
                yield run
            run = []
        triple = row["joint"], row["neutral"], row["motion"]
        if row["failure"]:
            assert triple == (0.0, 0.0, 0.0)
            continue
        if not run:
            close(triple[1], triple[2])
        run.append(triple)
    if run:
        yield run


def outcome(rows):
    valid = list(segments(rows))
    n = len(rows)
    metrics = Counter()
    for seg in valid:
        top = solve(seg)
        if len(seg) <= 10:
            close(top, exhaust(seg))
            metrics["enumerated"] += 1
            metrics["paths"] += 2 ** len(seg)
        joint, neutral, motion = (fsum(v) for v in zip(*seg))
        relaxed = fsum(map(max, seg))
        assert top + 2e-12 >= max(joint, motion) and top <= relaxed + 2e-12
        metrics.update(
            dict(
                relaxed=relaxed,
                optimal=top,
                joint=joint,
                neutral=neutral,
                motion=motion,
                fixed_run=max(motion, joint),
                loose=int(relaxed > top + 1e-10),
            )
        )
    totals = {
        k: metrics[k] / n
        for k in ("joint", "motion", "neutral", "fixed_run", "optimal", "relaxed")
    }
    actual = {}
    for k in ("input", "displaced"):
        data = [r[k] for r in rows]
        b = fsum(q["value"] for q in data) / n
        direct = fsum((r["motion"] - r["joint"]) for r in rows if r[k]["motion"]) / n
        entry = fsum((r["neutral"] - r["motion"]) for r in rows if r[k]["entry"]) / n
        close(b, totals["joint"] + direct + entry)
        assert b <= totals["optimal"] + 1e-10
        actual[k] = dict(
            f1=b,
            selection=direct,
            lost_location=entry,
            entries=sum(q["entry"] for q in data),
            gap=totals["optimal"] - b,
            helped=sum(r[k]["entry"] and r["neutral"] > r["motion"] for r in rows),
            hurt=sum(r[k]["entry"] and r["neutral"] < r["motion"] for r in rows),
        )
    return dict(
        n=n,
        runs=len(valid),
        enumerated=metrics["enumerated"],
        paths=metrics["paths"],
        loose=metrics["loose"],
        failed=sum(r["failure"] for r in rows),
        values=totals,
        policy=actual,
    )


def main(pin):
    t, b = s.begin(
        "switch",
        s.R / "switches.py",
        old.s.R / "seal.py",
        s.R / "seal.py",
        s.R / "grade.py",
        s.path("check"),
        s.path("result"),
        c.check(s.A / "switches.md", PLAN),
        s.A / "kernel.json",
        "research/formal/ConditionalReading.lean",
        s.E / "conditional_reader.py",
        s.E / "turn_reader.py",
    )
    audit = s.read("check", pin)
    assert audit["verified"]
    result = s.read("result", audit["result"])
    release = s.read("seal", result["seal"])
    docs = seal.sources(release["runs"])
    info = Counter()
    key = c.rows(s.W / FILE, reconstruct(result, docs["full"], info))
    rows = list(c.consume(s.W / FILE, key))
    findings = {p: outcome([r for r in rows if r["panel"] == p]) for p in g.FIRST}
    for p, case in findings.items():
        close(case["policy"]["input"]["f1"], result["scores"][p]["full"]["all"]["f1"])
        close(
            case["policy"]["displaced"]["f1"],
            result["scores"][p]["full_displaced"]["all"]["f1"],
        )
        print(p, case, flush=True)
    s.finish(
        "switch",
        t,
        b,
        check=pin,
        files={FILE: key},
        proof=info,
        summary=findings,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
