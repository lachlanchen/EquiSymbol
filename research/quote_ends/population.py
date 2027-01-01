"""Reserve new questions and matched article pairs before any training."""

from collections import Counter
from itertools import chain
import sys
from zipfile import ZIP_STORED, ZipFile

import orjson
from research.answer_bridge import population as old
from research.carried_answer import (
    acquire,
    population as practice,
    select,
    study as carry,
)
from research.carried_answer.population import (
    requests,
    TRAIN,
    DEV,
    LABELS,
    MEDIA,
    INPUTS,
)
from research.reading_across_pages import data as hotpot
from research.crossed_lessons import study as cx
from research.crossed_lessons.population import inventory, earlier_sources
from . import study as s
from .study import c, key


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


def previous(panel):
    roster = {r["id"]: r for r in cx.rows(panel, DEV)}
    assert len(roster) == 256
    found = []
    for raw in acquire.documents("dev"):
        uid = cx.key("case", raw["_id"])
        if uid not in roster:
            continue
        item = select.extract(raw, Counter())
        expected = roster.pop(uid)
        assert (
            item
            and item["first"] == expected["first"]
            and item["whole"] == expected["whole"]
            and item["second"] in expected["second"]
        )
        found.append(item)
    assert not roster and len(inventory([found])) == 512
    return found


def main(pin):
    if pin != s.PLAN:
        raise ValueError("Supply the source design.")
    t, b = s.begin(
        "population",
        *practice.dependencies(),
        cx.R / "population.py",
        c.check(cx.path("population"), s.PREVIOUS_DATA),
        c.check(cx.path("ordinary"), s.ORDINARY),
        c.check(cx.path("check"), s.CHECK),
        carry.R / "study.py",
        s.R / "population.py",
        carry.path("population"),
        carry.path("carry"),
        carry.path("read"),
        carry.path("check"),
        hotpot.FILES,
        hotpot.PROTOCOL,
        "research/reading_across_pages/data.py",
    )
    inputs = hotpot.files()
    b.update(c.pins(p for p in inputs if p.name.startswith("validation-")))
    doc = carry.read("population", s.PRIOR_INPUTS)
    parent = carry.read("carry", s.PRIOR_TRAIN)
    published = carry.read("read", s.PRIOR_READ)
    audit = carry.read("check", s.PRIOR_CHECK)
    assert parent["verified"] and published["verified"] and audit["verified"]
    assert (
        published["files"][s.PARENT.name] == s.PIN
        and c.read(s.PARENT, s.PIN)["fit"] == s.PRIOR_TRAIN
    )
    for part in ("train", "dev"):
        assert (
            acquire.source(part).resolve()
            == carry.file(doc, part + ".parquet").resolve()
        )
    older, old_titles, other_titles = earlier_sources(doc, inputs)
    wiki = [pair for pair in carry.rows(doc, TRAIN) if pair[0]["source"] == "wiki"]
    assert len(wiki) == 4096
    prior = cx.read("population", s.PREVIOUS_DATA)
    assert prior["qualification"] and prior["verified"]
    extra = list(cx.rows(prior, TRAIN))
    assert len(extra) == 12278
    wiki.extend(extra)
    prior_development = previous(prior)
    old_titles.update(inventory([prior_development]))
    used = {r["id"] for group in wiki for r in group}
    old_training = select.observed(wiki)
    titles = inventory(wiki)
    old_problems = list(practice.previous())
    ask, bodies = [], []
    for _, _, rows in old_problems:
        for x in rows:
            ask.extend((x["whole"], x["prompt"]))
            bodies.extend((x["first"], x["second"]))
    panel = select.history(ask, bodies)
    mu = list(chain.from_iterable(practice.first.rows(old_problems[0][1], old.TRAIN)))
    assert len(mu) == 14336
    mu_train = select.history(
        [q for r in mu for q in old.asked(r)], [x for r in mu for x in old.bodies(r)]
    )
    ed = c.read(practice.first.path("edition"), s.EDITION)
    with ZipFile(c.check(old.ARCHIVE, ed["archive"])) as z:
        excluded = orjson.loads(z.read(ed["members"]["excluded"]["file"]))
    queries, library, meta = old.inherited(excluded)
    guard, _ = old.spans.protected()
    press = old.printshop.Print("en")
    flow = Counter()
    tags = old_titles | titles | other_titles
    index = [
        (queries, library, set()),
        mu_train,
        panel,
        older,
        old_training,
        select.observed([prior_development]),
    ]
    candidates = select.accepted(
        acquire.documents("dev"), flow, guard, tags, index, press
    )
    fresh = list(select.pairs(candidates, "dev", s.PAIRS))
    devnames = inventory(fresh)
    assert not (devnames & tags) and len(devnames) == 4 * len(fresh)
    print("eligible pairs", len(fresh), dict(flow), flush=True)
    for group in fresh:
        for r in group:
            assert r["id"] not in used and not practice.blocked(r, index)
    files, metrics = paint(fresh, press)
    assert len(fresh) <= 128
    s.finish(
        "population",
        t,
        b,
        verified=True,
        qualification=len(fresh) >= 48,
        files=files,
        development={**select.report(fresh), **metrics},
        flow=dict(flow),
        original=s.PREVIOUS_DATA,
        history=dict(
            training_questions=len(used),
            training_titles=len(titles),
            earlier_titles=len(old_titles),
            hotpot_titles=len(other_titles),
            native=meta,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
