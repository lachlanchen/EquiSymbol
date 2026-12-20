"""Scores for complete, unedited answers to a change of request and medium."""

from collections import Counter, defaultdict
from decimal import Decimal
import json
import re
import unicodedata

import numpy as np

from . import cases as s
from . import closure
from .free import ARMS, TEST, p, c

# A sign is optional. If commas are used they must delimit whole thousands.
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
SCALAR = re.compile(NUMBER)
SUBNUMBER = re.compile(r"(?<![0-9])" + NUMBER + r"(?![0-9])")
ROUTES = tuple(f"{form}/{view}" for form in s.OPTIONS for view in s.VIEWS)
REPEATS = 10_000


def normalize(x):
    return unicodedata.normalize("NFKC", x).replace("−", "-").strip()


def spaces(x):
    return " ".join(unicodedata.normalize("NFKC", x).split())


def number(x):
    value = normalize(str(x))
    if SCALAR.fullmatch(value):
        return Decimal(value.replace(",", ""))
    return None


def rate(out, correct, form, choices=None):
    """A hypothetical match in a clipped or uninterpretable string earns no credit."""
    if form not in s.OPTIONS:
        raise ValueError(form)
    stop = out["stop"] if out is not None else "missing"
    valid = bool(out and out["valid"] and stop in c.STOP and out["text"] is not None)
    text = out["text"] if valid else ""
    short = form == s.SHORT
    if choices is not None:
        label = spaces(correct).upper()
        if label not in choices or any(len(k) != 1 for k in choices):
            raise ValueError("Invalid option labels")
        ref = True
        full = spaces(text)
        head = full[:1].upper()
        loose = bool(head == label and (len(full) == 1 or not full[1].isalnum()))
        # A well-formed but wrong extended reply must still quote a complete option.
        format_ok = head in choices and (
            len(full) == 1 if short else full[1:] == ". " + spaces(choices[head])
        )
        exact = format_ok and head == label
        last = loose
    else:
        ref = correct is not None and number(correct) is not None
        lines = normalize(text).splitlines()
        trailing = number(lines[-1]) if lines else None
        prior = "\n".join(lines[:-1])
        work = bool(re.search(r"[0-9]", prior) and re.search(r"[+\-*/=×÷]", prior))
        format_ok = trailing is not None and (len(lines) == 1 if short else work)
        exact = ref and format_ok and trailing == number(correct)
        found = SUBNUMBER.findall(normalize(text))
        loose = bool(ref and found and number(found[-1]) == number(correct))
        last = ref and trailing == number(correct)
    return dict(
        stop=stop,
        valid=valid,
        gradable=ref,
        format=format_ok,
        loose=loose,
        endpoint=last,
        exact=bool(valid and exact),
        paired_text=out["visible"] if out is not None else None,
    )


def gold(rows):
    """Called after the combined freeze. Rejoin by publisher address and question."""
    s.verify_inputs()
    result = {}
    src = {x["id"]: x for x in rows}
    book = s.pq.read_table(
        s.DATA / "openbook.parquet",
        columns=["id", "question_stem", "choices", "answerKey"],
        use_threads=False,
    ).to_pylist()
    for i, r in enumerate(book):
        ident = f"book/{i}"
        assert (
            src[ident]["question"] == r["question_stem"]
            and src[ident]["family"] == r["id"]
        )
        assert all(q.startswith(s.stem(r) + "\n") for q in src[ident]["requests"])
        opts = r["choices"]
        choices = dict(zip(opts["label"], opts["text"], strict=True))
        assert len(choices) == len(opts["label"]) and r["answerKey"] in choices
        result[ident] = (r["answerKey"], choices)
    groups = {}
    for part, file in (("math", "math.jsonl"), ("noise", "distractor.jsonl")):
        with (s.DATA / file).open() as f:
            for i, line in enumerate(f):
                z = json.loads(line, parse_float=Decimal)
                ident = f"{part}/{i}"
                assert z["input"] == src[ident]["question"]
                key = next(k for k in ("golden", "answer", "target") if k in z)
                value = str(z[key])
                result[ident] = (value, None)
                if part == "noise":
                    before = "original/" + src[ident]["family"]
                    assert z["original"] == src[before]["question"]
                    groups.setdefault(before, []).append(value)
    for ident, values in groups.items():
        assert len(values) == 6
        if len(set(values)) != 1 and len({number(x) for x in values}) != 1:
            raise ValueError("Conflicting references for one distractor family")
        result[ident] = (values[0], None)
    if set(result) != set(src):
        raise ValueError("Incomplete reference join")
    return result


def outputs(meta, family):
    outs = {}
    for arm in meta["releases"][family]:
        pairs = {}
        for row in closure.records(meta, family, arm):
            key = (row["id"], row["view"])
            if key in pairs:
                raise ValueError("Repeated request")
            pairs[key] = row["record"]
        if len(pairs) != meta["replay"][family][arm]["calls"]:
            raise ValueError("Incomplete responses")
        outs[arm] = pairs
    return outs


def join(meta):
    panel, _ = p.panel(meta["inputs"])
    _, studies, _ = s.load(p.CHOICE)
    assert studies == [
        {**x, "matches": y["matches"]} for x, y in zip(s.held(), studies, strict=True)
    ]
    requests = {(x["id"], v) for x in panel for v in s.VIEWS if x["views"][v]}
    outs = outputs(meta, TEST)
    assert set(outs) == set(ARMS) and all(set(m) == requests for m in outs.values())
    ref = gold(studies)
    for i, x in enumerate(studies):
        ident = x["id"]
        correct, choices = ref[ident]
        scores = defaultdict(dict)
        for j, form in enumerate(s.OPTIONS):
            request = panel[2 * i + j]
            assert (request["text"], request["form"], request["parent"]) == (
                x["requests"][j],
                form,
                ident,
            )
            for v in s.VIEWS:
                key = (request["id"], v)
                for arm in ARMS:
                    scores[arm][form + "/" + v] = rate(
                        outs[arm].get(key), correct, form, choices
                    )
        yield dict(
            id=ident,
            part=x["part"],
            family=x["family"],
            matches=x["matches"],
            scores=scores,
        )


def interval(d):
    """PCG64, in bounded blocks, with all views of a sampling unit kept together."""
    d = np.asarray(d, dtype=np.float64)
    if not len(d) or d.ndim != 1 or not np.isfinite(d).all():
        raise ValueError("Need a finite, nonempty sample")
    g = np.random.Generator(np.random.PCG64(s.SEED))
    boot = []
    for start in range(0, REPEATS, 250):
        a = g.integers(0, len(d), size=(min(REPEATS - start, 250), len(d)))
        boot.extend(d[a].mean(axis=1))
    return dict(
        n=len(d),
        positive=int((d > 0).sum()),
        negative=int((d < 0).sum()),
        mean=float(d.mean()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def contrasts(values):
    return {
        f"{arm}-{other}": interval(
            np.subtract(values[arm], values[other], dtype=np.float64)
        )
        for i, arm in enumerate(ARMS)
        for other in ARMS[:i]
    }


def summarize(rows):
    if not rows:
        return None
    if len({x["part"] for x in rows}) > 1:
        raise ValueError("Do not pool corpora")
    detail, combined, joint = {}, {}, {}
    for arm in ARMS:
        cases = [r["scores"][arm] for r in rows]
        detail[arm] = {}
        for route in ROUTES:
            seq = [x[route] for x in cases]
            detail[arm][route] = dict(
                stops=Counter(y["stop"] for y in seq),
                **{
                    k: sum(x[k] for x in seq)
                    for k in (
                        "valid",
                        "gradable",
                        "format",
                        "loose",
                        "endpoint",
                        "exact",
                    )
                },
            )
        scores = {
            k: [all(x[r][k] for r in ROUTES) for x in cases]
            for k in ("exact", "format", "loose", "endpoint", "valid")
        }
        joint[arm] = scores["exact"]
        both = {}
        for key in (*s.OPTIONS, *s.VIEWS):
            keep = [r for r in ROUTES if key in r.split("/")]
            assert len(keep) == 2
            both[key] = sum(all(x[r]["exact"] for r in keep) for x in cases)
        combined[arm] = dict(**{k: sum(seq) for k, seq in scores.items()}, both=both)
    counts = Counter(x["family"] for x in rows)
    families = list(counts)
    # The six distractors describe one original, never six independent originals.
    if len(families) != len(rows):
        if rows[0]["part"] != "noise":
            raise ValueError("Repeated sampling unit")
        groups = defaultdict(list)
        for i, x in enumerate(rows):
            groups[x["family"]].append(i)
        joint = {
            a: [
                sum(v[i] for i in indices) / len(indices) for indices in groups.values()
            ]
            for a, v in joint.items()
        }
    return dict(
        n=len(rows),
        families=len(families),
        joint=combined,
        routes=detail,
        paired=contrasts(joint),
    )


def robust(rows):
    groups = defaultdict(list)
    for x in rows:
        if x["part"] in ("original", "noise"):
            groups[x["family"]].append(x)
    assert len(groups) == 60
    result = {}
    values = {}
    for arm in ARMS:
        before, after, perfect = [], [], []
        for group in groups.values():
            assert [x["part"] for x in group] == ["original"] + ["noise"] * 6
            ok = [int(all(x["scores"][arm][k]["exact"] for k in ROUTES)) for x in group]
            before.append(ok[0])
            after.append(sum(ok[1:]) / 6)
            perfect.append(int(all(ok)))
        values[arm] = perfect
        result[arm] = dict(
            all_seven=sum(perfect),
            original=sum(before),
            distractor_instead=interval(np.subtract(after, before)),
        )
    return dict(families=len(groups), per_arm=result, paired=contrasts(values))


def summarize_all(rows):
    by = {}
    for part in s.HOLD:
        sample = [x for x in rows if x["part"] == part]
        by[part] = {"all": summarize(sample)}
        for state, name in [(False, "no_recorded_match"), (True, "recorded_match")]:
            by[part][name] = summarize(
                [x for x in sample if any(x["matches"].values()) == state]
            )
    return dict(collections=by, distraction=robust(rows))
