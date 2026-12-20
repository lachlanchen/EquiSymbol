"""Measure free reading, page dependence and the locations used on each step."""

from collections import Counter
import sys
import unicodedata

import numpy as np
from . import closure, generate as g, project, paper
from .study import E, R, W, SEED, LANGS, ARMS, FITS, c, publish, start

DRAWS = 10000


def clean(t):
    return unicodedata.normalize("NFKC", t).strip()


def units(t):
    """Count Han by character, other letters and numbers by run."""
    buf = ""
    for ch in clean(t).casefold():
        han = unicodedata.name(ch, "").startswith("CJK UNIFIED IDEOGRAPH-")
        if han or not ch.isalnum():
            if buf:
                yield buf
                buf = ""
            if han:
                yield ch
        else:
            buf += ch
    if buf:
        yield buf


def f1(s, t):
    sa, sb = Counter(units(s)), Counter(units(t))
    z = sum(sa.values()) + sum(sb.values())
    return 2 * sum((sa & sb).values()) / z if z else 0.0


def read_piece(w, att):
    chosen = int(att.argmax())
    return dict(
        top=chosen,
        hit=chosen in {i for i, _ in w},
        mass=sum(float(att[i]) for i, _ in w),
        cells=len(w),
        share=len(w) / len(att),
    )


def grade(r, expected, code, weights, attention=None):
    # Use the addressed first wording in all measures. Extra references
    # are retained at their original addresses in the source release.
    t = r["text"]
    valid = t is not None and r["stop"] in c.STOP
    if valid != r["valid"] or not clean(expected):
        raise ValueError("Inconsistent spelling, reference or stop")
    exact = valid and clean(expected) == clean(t)
    literal = valid and expected == t
    out = dict(
        exact=exact,
        literal=literal,
        valid=valid,
        stop=r["stop"],
        shape=r["size"],
        decisions=len(r["feedback"]),
        visible=r["visible"],
        contains=valid and clean(expected) in clean(t),
        f1=f1(t, expected) if valid else 0.0,
    )
    if attention is not None:
        if len(attention) != len(r["feedback"]) or not weights:
            raise ValueError("Missing decision or site")
        out["first"] = read_piece(weights[0], attention[0])
        if literal and tuple(r["feedback"][:-1]) == tuple(code):
            out["path"] = [
                read_piece(w, a) for w, a in zip(weights, attention[:-1], strict=True)
            ]
    return out


def annotated(bank):
    """Read the sealed addresses only after complete output closure."""
    docs = project.material(bank.src, "panel")
    truth = project.material(bank.src, "references")
    arch = bank.src["exams"]
    codec = project.partner_bytes()
    rows = []
    original = {}
    if len(bank.rows) != 2 * len(docs):
        raise ArithmeticError("Need two original questions per page")
    for doc, gold, meta in zip(docs, truth, arch, strict=True):
        key = doc["key"]
        if (
            gold["key"] != key
            or meta != project.sources.describe(doc) | {"donor": doc["donor"]}
            or key in original
        ):
            raise ValueError("Reference address does not match page")
        sheet = project.picture_page(doc, False)
        rgb = original[key] = project.ink.visual_hash(sheet.image)
        if len(doc["questions"]) != 2:
            raise ValueError("Expected two questions")
        for q, sites in zip(doc["questions"], gold["sites"], strict=True):
            r = bank.rows[len(rows)]
            vv = r["variants"]
            pg, ask = vv["photo"]["planes"]
            qsheet = project.picture_question(doc, q, False)
            if (
                (r["id"], r["key"], r["lang"], r["row"])
                != (q["id"], key, doc["lang"], len(rows))
                or pg["rgb"] != rgb
                or ask["rgb"] != project.ink.visual_hash(qsheet.image)
                or vv["typed"]["planes"] != [pg]
                or vv["instructed"]["planes"] != [pg]
                or vv["text"]["planes"]
                or vv["exchanged"]["planes"][1] != ask
            ):
                raise ValueError("Changed image or question")
            a, b = sites[0]
            expected = doc["page"][a:b]
            code, weights = paper.targets(
                sheet, pg["grid"], doc["page"], sites[0], codec
            )
            rows.append((expected, code, weights))
    for r in bank.rows:
        donor = docs[r["row"] // 2]["donor"]
        if (
            r["variants"]["exchanged"]["planes"][0]["rgb"] != original[donor]
            or r["key"] == donor
        ):
            raise ValueError("Incorrect exchange")
    return rows


def metrics(bank, confirmations):
    targets = annotated(bank)
    graded = [
        dict(
            row=r["row"],
            key=r["key"],
            id=r["id"],
            lang=r["lang"],
            arms={a: {} for a in ARMS},
        )
        for r in bank.rows
    ]
    for a, info in confirmations.items():
        folder = W / "replies" / a
        with (folder / g.FILES[3]).open("rb") as fp:
            for x in c.consume(folder / g.FILES[0], info["files"][g.FILES[0]]):
                n, v = x["row"], x["view"]
                if (
                    any(
                        x[k] != val
                        for k, val in g.identity(bank.rows[n], v, x["batch"]).items()
                    )
                    or v in graded[n]["arms"][a]
                ):
                    raise ValueError("Repeated or changed row")
                att = None
                if a != "public" and v != "exchanged":
                    att = closure.attention(fp, x["trace"])
                graded[n]["arms"][a][v] = grade(x["record"], *targets[n], att)
    if any(set(row["arms"][a]) != set(g.views(a)) for row in graded for a in ARMS):
        raise ValueError("Partial panel")
    return graded


def stats(points):
    if not points:
        return None
    return dict(
        n=len(points),
        hit=sum(r["hit"] for r in points),
        mass=sum(r["mass"] for r in points) / len(points),
        uniform=sum(r["share"] for r in points) / len(points),
    )


def together(cases, pred):
    return [bool(pred(a, b)) for a, b in zip(cases[::2], cases[1::2], strict=True)]


def rollup(answers):
    rows = dict(
        n=len(answers),
        stops=dict(Counter(x["stop"] for x in answers)),
        both=sum(together(answers, lambda x, y: x["exact"] and y["exact"])),
        f1=sum(x["f1"] for x in answers) / len(answers),
        **{
            k: sum(x[k] for x in answers)
            for k in ("exact", "literal", "contains", "valid", "shape", "decisions")
        },
    )
    if "first" in answers[0]:
        first = [x["first"] for x in answers]
        traced = [x["path"] for x in answers if "path" in x]
        rows["attention"] = dict(
            first=stats(first),
            both_first=sum(together(first, lambda a, b: a["hit"] and b["hit"])),
            same_first=sum(together(first, lambda a, b: a["top"] == b["top"])),
            paths=len(traced),
            all_hits=sum(all(p["hit"] for p in path) for path in traced),
            pieces=stats([z for seg in traced for z in seg]),
        )
    return rows


def outcomes(data):
    for x, y in zip(data[::2], data[1::2], strict=True):
        if x["key"] != y["key"] or x["lang"] != y["lang"] or x["id"] == y["id"]:
            raise ValueError("Incorrect pairing")
    summary = {}
    flags = {}
    for arm in ARMS:
        vv = {v: [r["arms"][arm][v] for r in data] for v in g.views(arm)}
        desc = summary[arm] = {v: rollup(values) for v, values in vv.items()}
        photo = vv["photo"]
        flags[arm] = {
            v: together(r, lambda x, y: x["exact"] and y["exact"])
            for v, r in vv.items()
        }
        if "exchanged" in vv:
            pairs = list(zip(photo, vv["exchanged"], strict=True))
            yes = [p["exact"] and not d["exact"] for p, d in pairs]
            flags[arm]["primary"] = together(yes, lambda a, b: a and b)
            desc["exchange"] = dict(
                primary=sum(flags[arm]["primary"]),
                intact_only=sum(yes),
                donor_only=sum(d["exact"] and not p["exact"] for p, d in pairs),
                stable_credit=sum(d["exact"] and p["exact"] for p, d in pairs),
                same_display=sum(d["visible"] == p["visible"] for p, d in pairs),
            )
        if arm in FITS:
            pairs = [
                (r["arms"][arm]["photo"], r["arms"]["silent-" + arm]["photo"])
                for r in data
            ]
            desc["residual"] = dict(
                visible_changed=sum(a["visible"] != b["visible"] for a, b in pairs),
                gains=sum(a["exact"] and not b["exact"] for a, b in pairs),
                losses=sum(b["exact"] and not a["exact"] for a, b in pairs),
            )
    return summary, flags


def contrasts():
    for a, b in (("write", "public"), ("follow", "public"), ("follow", "write")):
        for v in ("primary", "photo", "typed"):
            yield a + "-" + b + "/" + v, (a, v), (b, v)
    for a in FITS:
        yield a + "-mute/photo", (a, "photo"), ("silent-" + a, "photo")
        yield a + "-instruction/typed", (a, "typed"), ("public", "instructed")
        yield a + "-text/typed", (a, "typed"), ("public", "text")


def interval(point, draw):
    return dict(delta=float(point), ci=np.quantile(draw, [0.025, 0.975]).tolist())


def comparison(table):
    rng = np.random.Generator(np.random.PCG64(SEED))
    acc = {}
    out = {}
    for lang in LANGS:
        if lang not in table:
            continue
        flags = table[lang]
        n = len(flags["public"]["photo"])
        take = rng.integers(n, size=(DRAWS, n))
        out[lang] = {}
        for name, (a, v), (b, u) in contrasts():
            d = np.array(flags[a][v], int) - np.array(flags[b][u], int)
            if d.shape != (n,):
                raise ValueError("Unpaired result")
            point, draw = d.mean(), d[take].mean(1)
            out[lang][name] = dict(
                interval(point, draw),
                gains=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
            if lang in LANGS[:2]:
                s, x = acc.get(name, (0, 0))
                acc[name] = (s + point / 2, x + draw / 2)
    if not all(k in out for k in LANGS[:2]):
        raise ValueError("Missing principal language")
    out["mean"] = {k: interval(*v) for k, v in acc.items()}
    return out


def choose(comp):
    qualified = {}
    for arm in FITS:
        key = arm + "-public/"
        checks = dict(paired=comp["mean"][key + "primary"]["ci"][0] > 0)
        for lang in LANGS[:2]:
            checks[lang] = comp[lang][key + "primary"]["delta"] > 0
            checks[lang + "_typed"] = comp[lang][key + "typed"]["delta"] >= -0.02
        qualified[arm] = dict(checks=checks, passed=all(checks.values()))
    evidence = comp["mean"]["follow-write/primary"]["ci"][0] > 0
    winner = None
    for arm in ("follow", "write") if evidence else FITS:
        if qualified[arm]["passed"]:
            winner = arm
            break
    return dict(qualified=qualified, predictive=evidence, eligible=winner)


def run(pin):
    tick = start("result")
    bank, checks = closure.authenticated(pin)
    graded = metrics(bank, checks)
    lang, table = {}, {}
    for k in LANGS:
        group = [r for r in graded if r["lang"] == k]
        if group:
            lang[k], table[k] = outcomes(group)
    comp = comparison(table)
    decision = choose(comp)
    publish(
        "result",
        dict(
            bindings=c.pins((R / "grade.py",)),
            freeze=pin,
            total=len(graded),
            rows=c.rows(E / "grades.jsonl.gz", graded),
            languages=lang,
            contrasts=comp,
            decision=decision,
        ),
        tick,
    )
    print(decision)


if __name__ == "__main__":
    run(*sys.argv[1:])
