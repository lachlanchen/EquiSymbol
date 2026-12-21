"""Re-derive sentence judgments by direct per-glyph comparison and repeat the paired intervals."""

from collections import defaultdict
from functools import lru_cache
import sys
import numpy as np
from . import emit, study as s
from .study import c
from equisymbol.visual_dialogue import gap_decision as g

LEDGER = s.W / "sentence-scores.jsonl.gz"


@lru_cache(maxsize=65536)
def digest(ch, face):
    return g.stamp(ch, face).digest


def compare(item, answer, x, y, face, read):
    want = x != y
    different = [i for i, (left, right) in enumerate(zip(x, y)) if left != right]
    one = len(x) == len(y) and len(different) == 1
    try:
        original = [digest(ch, face) for ch in x]
    except (ValueError, OSError):
        original = None
    try:
        reference = [digest(ch, face) for ch in y]
    except (ValueError, OSError):
        reference = None
    if original != answer.get("ink"):
        raise ValueError("Original cell stream")
    rev = (
        original is not None
        and reference is not None
        and all(read.get(a) == b for a, b in zip(original, x))
        and all(read.get(a) == b for a, b in zip(reference, y))
    )
    for j, (arm, policy) in enumerate(
        (a, p) for a in g.ARMS for p in ("free", "required")
    ):
        q = answer.get("arms", {}).get(arm, {}).get("offer")
        predicted = (q and q["site"] == different[0]) if one else False
        at = bool(predicted)
        forced = None if original is None else list(original)
        if q:
            forced[q["site"]] = q["ink"]
        produced = (
            forced if q and (q["log_odds"] > 0 or policy == "required") else original
        )
        matches = produced is not None and produced == reference
        change = produced != original
        dec = bool(rev and "".join(read[k] for k in produced) == y)
        truth = [
            1,
            want,
            one,
            len(x) != len(y),
            reference is None or original is None,
            matches,
            change,
            matches and change and want,
            not want and change,
            want and not change,
            want and change and not matches,
            rev,
            dec,
            at,
            at and reference is not None and forced == reference,
        ]
        if item["readings"][j] != truth:
            raise ValueError("Individual score drift")
    if item["nonshort"] != (len(s.norm(x)) >= 8):
        raise ValueError("Short comparison")


def exact_bs(rows, section, domains, n_samples, seed):
    gen = np.random.Generator(np.random.PCG64(seed))
    hits = np.zeros((n_samples, 8, 2), dtype=np.int64)
    net = np.zeros((8, 15), dtype=np.int64)
    for domain in domains:
        members = defaultdict(list)
        for row in rows:
            if domain == row["domain"]:
                members[row["group"]].append(row["readings"])
        raw = np.asarray([np.asarray(members[k]).sum(axis=0) for k in sorted(members)])
        totals = raw.sum(axis=0)
        net += totals
        record = section["domains"][domain]
        if record["rows"] != int(totals[0, 0]) or record["sources"] != len(members):
            raise ValueError("Domain denominator mismatch")
        validate(totals, record["scores"])
        n = len(members)
        reduced = np.stack((2 * raw[:, :, 7], raw[:, :, 1] + raw[:, :, 6]), -1)
        for i in range(0, n_samples, 32):
            batch = min(32, n_samples - i)
            ids = gen.integers(n, size=(batch, n), dtype=np.int32)
            hits[i : i + batch] += reduced[ids].sum(axis=1)
    validate(net, section["scores"])
    boot = np.divide(
        hits[:, :, 0],
        hits[:, :, 1],
        where=hits[:, :, 1] != 0,
        out=np.zeros(hits.shape[:2]),
    )
    err = 0.0
    for j, (arm, policy) in enumerate(
        (a, p) for a in g.ARMS for p in ("free", "required")
    ):
        if j < 2:
            continue
        a = boot[:, j % 2] - boot[:, j]
        r = section["paired"][policy][arm]
        low, high = np.quantile(a, [0.025, 0.975])
        delta = (section["scores"][policy]["meaning"]["f1"] or 0) - (
            section["scores"][policy][arm]["f1"] or 0
        )
        err = max(
            err, abs(r["low"] - low), abs(r["high"] - high), abs(r["delta"] - delta)
        )
    if err > 1.0e-12 or c.digest(boot.astype("<f8").tobytes()) != section["draws"]:
        raise ArithmeticError("Bootstrap sample drift")
    return err


def validate(sum_table, report):
    for scores, (arm, policy) in zip(
        sum_table, ((a, p) for a in g.ARMS for p in ("free", "required")), strict=True
    ):
        expected = report[policy][arm]
        for key, v in zip(
            "total dirty one misaligned unprintable exact changed true false miss wrong reversible agree guess_site guess_word".split(),
            scores,
            strict=True,
        ):
            if int(v) != expected[key]:
                raise ValueError("Count " + key)
        (
            n,
            k,
            one,
            _,
            _,
            exact,
            changes,
            correct,
            damage,
            _,
            _,
            read,
            right,
            seen,
            word,
        ) = map(int, scores)

        def fraction(a, b):
            return a / b if b else None

        rates = dict(
            f1=fraction(2 * correct, k + changes),
            accuracy=fraction(exact, n),
            precision=fraction(correct, changes),
            recall=fraction(correct, k),
            harmful=fraction(damage, n - k),
            location=fraction(seen, one),
            single=fraction(word, one),
            transcription=fraction(right, read),
        )
        if not rates.items() <= expected.items():
            raise ValueError("Reported sentence rates")


def main(pin):
    t = s.begin("recount")
    r, b = s.load("result", pin)
    q, bq = s.load("verified", r["verified"])
    e, be = s.load("enrol", q["enrol"])
    d, bd = s.load("train-data", q["model"])
    b.update(bq | be | bd | s.bindings(s.P / "recount.py"))
    scores = c.consume(LEDGER, r["ledger"])
    predictions = c.consume(
        emit.ANSWERS / "responses.jsonl.gz", q["files"]["responses.jsonl.gz"]
    )

    def items(k):
        return c.consume(emit.ORIGINAL / k, e["files"][k])

    targets = {z["id"]: z for z in items("writing.jsonl.gz")}
    palette = g.Palette.open(c.check(emit.DATA / "atlas.npz", d["files"]["atlas.npz"]))
    tests = 0
    drift = 0.0
    for face, name in enumerate(emit.STYLES):
        lookup = {digest(ch, face): ch for ch in palette.chars[1:]}
        if len(lookup) != s.V - 1:
            raise ValueError("Alphabet ambiguity")
        group = []
        for src in items("reading.jsonl.gz"):
            answer = next(predictions)
            item = next(scores)
            gold = targets[src["id"]]
            if (
                answer["id"] != item["id"]
                or item["id"] != src["id"]
                or item["group"] != answer.get("source", c.digest(src["source"]))
                or item["face"] != face
                or item["domain"] != gold["domain"]
            ):
                raise ValueError("Folio join")
            compare(item, answer, src["source"], gold["target"], face, lookup)
            tests += 8
            group.append(item)
        for tag, rows in (
            ("all", group),
            ("nonshort", [x for x in group if x["nonshort"]]),
        ):
            drift = max(
                drift,
                exact_bs(rows, r["comparisons"][name][tag], s.DOMAINS, 10000, 1200434),
            )
            print(name, tag, tests, drift, flush=True)
    if next(predictions, None) is not None or next(scores, None) is not None:
        raise ValueError("Trailing ledger rows")
    root = r["comparisons"]["sans"]["all"]
    evidence = root["paired"]["free"]
    best = root["scores"]["free"]["meaning"]
    a = evidence["markov"]["low"] > 0
    h = evidence["permutation"]["low"] > 0
    release = bool(
        best["precision"]
        and best["precision"] > 0.5
        and best["harmful"] is not None
        and best["harmful"] < 0.05
    )
    if r["decision"] != dict(
        relative_to_markov=a,
        relative_to_permutation=h,
        shape_claim=a and h,
        precision_and_safety=release,
        advisory=a and h and release,
    ):
        raise ValueError("Acceptance")
    s.finish(
        "recount",
        t,
        b,
        result=pin,
        observations=tests,
        maximum_drift=float(drift),
        bootstrap_values=10000 * 8 * 4,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
