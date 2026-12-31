"""Hold back the questions before fitting and keep support labels off the reader."""

from __future__ import annotations

import sys
from collections import Counter
from itertools import chain
from zipfile import ZIP_STORED, ZipFile

import orjson

from research.answer_bridge import population as old
from research.answer_bridge import study as first
from research.retained_actions import study as later

from . import acquire, select
from . import study as s
from .study import c, key

TRAIN = "train.gz"
DEV = "requests.gz"
LABELS = "ground.gz"
MEDIA = "pages.zip"
INPUTS = ("first", "second", "whole", "together")
OLDER = {
    "early": (first, "population", s.MU, 128),
    "second": (later, "panel", s.PREVIOUS, 92),
}


def previous():
    for label, (owner, step, pin, n) in OLDER.items():
        doc = owner.read(step, pin)
        rows = list(owner.rows(doc, old.INPUTS))
        assert n == len(rows) and doc["verified"]
        for i, x in enumerate(rows):
            assert x["i"] == i and x["donor"] == i ^ 1
            assert x["second"] == rows[i ^ 1]["second"]
            assert x["together"] == x["first"] + " " + x["second"]
        yield label, doc, rows


def requests(group):
    joint = " ".join(v["second"] for v in group)
    for r in group:
        yield dict(
            first=r["first"],
            second=joint,
            whole=r["whole"],
            together=r["first"] + " " + joint,
        )


def paint(groups, press):
    prompts = []
    refs = []
    seen = set()
    marks = 0
    with ZipFile(s.W / MEDIA, "x", compression=ZIP_STORED) as z:
        for j, group in enumerate(groups):
            for it, obj in enumerate(requests(group)):
                r = group[it]
                i = 2 * j + it
                uid = key("case", r["id"])
                images = {}
                for k in INPUTS:
                    assert 1 <= len(obj[k]) <= (select.LIMIT if k == "whole" else 4096)
                    im, pts = press.print(obj[k])
                    assert len(pts) == len(obj[k]) and im.mode == "L"
                    marks += len(pts)
                    raw = old.printshop.encode(im, "clean")
                    image = c.digest(raw)
                    if image not in seen:
                        seen.add(image)
                        z.writestr(image, raw)
                    images[k] = image
                prompts.append(
                    dict(i=i, donor=i ^ 1, pair=j, id=uid, images=images, **obj)
                )
                refs.append(
                    dict(
                        i=i,
                        id=uid,
                        original=r["id"],
                        entity=r["entity"],
                        final=r["final"],
                        aliases=[],
                        kind=r["kind"],
                        relation=r["relation"],
                    )
                )
    files = {
        MEDIA: c.sha(s.W / MEDIA),
        DEV: c.rows(s.W / DEV, prompts),
        LABELS: c.rows(s.W / LABELS, refs),
    }
    for a, b in zip(prompts[::2], prompts[1::2], strict=True):
        assert a["images"]["second"] == b["images"]["second"]
        assert a["images"]["whole"] != b["images"]["whole"]
    return files, dict(
        count=len(prompts),
        ids=c.digest("".join(r["id"] for r in refs)),
        images=len(INPUTS) * len(refs),
        unique=len(seen),
        marks=marks,
    )


def dependencies():
    return [
        *old.dependencies(),
        first.path("population"),
        later.path("panel"),
        "research/answer_bridge/study.py",
        "research/retained_actions/study.py",
        s.R / "acquire.py",
        s.R / "population.py",
        s.R / "select.py",
    ]


def blocked(r, items):
    return any(
        select.norm(r["whole"]) in qs
        or any(k in docs or mask.hit(k) for k in map(select.norm, old.bodies(r)))
        for qs, mask, docs in items
    )


def main(pin):
    if pin != s.PLAN:
        raise ValueError("Supply the agreed source design")
    t, b = s.begin("population", *dependencies())
    assert acquire.DATA == s.W.resolve()
    guard, _ = old.spans.protected()
    press = old.printshop.Print("en")
    prior = list(previous())
    summaries = {}
    old_q, old_p = [], []
    for label, doc, rows in prior:
        summaries[label] = dict(
            count=len(rows),
            sources=doc["files"][old.INPUTS],
            images=doc["files"][old.MEDIA],
        )
        for r in rows:
            old_q.extend([r["whole"], r["prompt"]])
            old_p.extend([r["first"], r["second"]])
    prev = select.history(old_q, old_p)
    mu = list(first.rows(prior[0][1], old.TRAIN))
    assert len(mu) == 7168 and all(len(x) == 2 for x in mu)
    all_mu = list(chain.from_iterable(mu))
    mu_block = select.history(
        [q for r in all_mu for q in old.asked(r)],
        [p for r in all_mu for p in old.bodies(r)],
    )
    ed = c.read(first.path("edition"), s.EDITION)
    with ZipFile(c.check(old.ARCHIVE, ed["archive"])) as z:
        exclusions = orjson.loads(z.read(ed["members"]["excluded"]["file"]))
    qs, hist, meta = old.inherited(exclusions)
    reasons = Counter()
    candidates = select.accepted(
        acquire.documents("dev"),
        reasons,
        guard,
        set(),
        [(qs, hist, set()), prev, mu_block],
        press,
    )
    fresh = list(select.pairs(candidates, "dev", s.PAIRS))
    del candidates, qs, hist, mu_block
    print("new pairs", len(fresh), dict(reasons), flush=True)
    if not fresh:
        s.finish(
            "population",
            t,
            b,
            verified=True,
            qualification=False,
            edition=acquire.REF,
            development=dict(flow=dict(reasons), pairs=0),
        )
        return
    held = select.observed(fresh)
    unused = {
        select.norm(name) for group in fresh for r in group for name in r["titles"]
    }
    assert len(unused) == 4 * len(fresh)
    train_flow = Counter()
    train_source = select.accepted(
        acquire.documents("train"), train_flow, guard, unused, [prev, held]
    )
    extra = list(select.pairs(train_source, "train", 4096))
    print("training pairs", len(extra), dict(train_flow), flush=True)
    eligible = [
        [
            dict(
                source="mu",
                **{
                    k: x[k]
                    for k in ("id", "first", "second", "whole", "entity", "final")
                },
            )
            for x in group
        ]
        for group in mu
        if all(len(x["whole"]) <= select.LIMIT for x in group)
    ]
    assert eligible
    training = eligible + extra
    files, pop = paint(fresh, press)
    files[TRAIN] = c.rows(s.W / TRAIN, training)
    files.update({k + ".parquet": a[1] for k, a in acquire.FILES.items()})
    ids = set()
    for group in s.rows(dict(files=files), TRAIN):
        assert len(group) == 2
        for r in group:
            ref = (r["source"], r["id"])
            assert ref not in ids and not blocked(r, (prev, held))
            ids.add(ref)
            assert (
                len(r["whole"]) + 97 <= 256
                and r["entity"] in r["first"]
                and r["final"] in r["second"]
            )
    assert len(ids) == 2 * len(training)
    for k in files:
        c.check(s.W / k, files[k])
    s.finish(
        "population",
        t,
        b,
        verified=True,
        qualification=len(fresh) >= 40 and len(extra) >= 1024,
        edition=acquire.REF,
        sizes={k: a[0] for k, a in acquire.FILES.items()},
        files=files,
        development=dict(**pop, flow=dict(reasons), **select.report(fresh)),
        training=dict(
            mu_pairs=len(eligible),
            mu_excluded=len(mu) - len(eligible),
            wiki=select.report(extra),
            flow=dict(train_flow),
            pairs=len(training),
        ),
        prior=summaries,
        inventory=meta,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
