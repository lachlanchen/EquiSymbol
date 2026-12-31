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


def permit(group):
    a, b = group
    return not any(
        select.norm(value) in select.norm(target["whole"])
        for source, target in ((a, b), (b, a))
        for value in (source["entity"], source["final"])
    )


def checked_pairs(raw, remove, flow):
    for r in raw:
        if r["id"] in remove:
            flow["id"] += 1
        else:
            yield r


def inventory(groups):
    return {select.norm(x) for group in groups for r in group for x in r["titles"]}


def earlier_sources(doc, paths):
    known = {row["id"]: row for row in carry.rows(doc, DEV)}
    assert len(known) == 192
    papers = []
    for raw in acquire.documents("dev"):
        uid = carry.key("case", raw["_id"])
        if uid in known:
            hit = select.extract(raw, Counter())
            saved = known.pop(uid)
            assert (
                hit
                and hit["whole"] == saved["whole"]
                and hit["first"] == saved["first"]
                and hit["second"] in saved["second"]
            )
            papers.append(hit)
    assert not known
    names = inventory([papers])
    assert len(names) == 384
    # No supporting fact or answer fields in this projection.
    questions = set()
    hot = set()
    n = 0
    for _, q, articles, unused in hotpot.sources(
        [z for z in paths if z.name.startswith("validation-")]
    ):
        assert unused is None
        n += 1
        questions.add(select.norm(q))
        hot.update(select.norm(k) for k, _ in articles)
    assert n == 7405
    earlier = select.observed([papers])
    earlier[0].update(questions)
    return earlier, names, hot


def main(pin):
    if pin != s.PLAN:
        raise ValueError("Supply the source design.")
    t, b = s.begin(
        "population",
        *practice.dependencies(),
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
    used = {r["id"] for group in wiki for r in group}
    old_training = select.observed(wiki)
    titles = inventory(wiki)
    previous = list(practice.previous())
    ask, bodies = [], []
    for _, _, rows in previous:
        for x in rows:
            ask.extend((x["whole"], x["prompt"]))
            bodies.extend((x["first"], x["second"]))
    panel = select.history(ask, bodies)
    mu = list(chain.from_iterable(practice.first.rows(previous[0][1], old.TRAIN)))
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
    index = [(queries, library, set()), mu_train, panel, older, old_training]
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
    history = dict(
        native=meta,
        prior_questions=len(used),
        training_titles=len(titles),
        old_titles=len(old_titles),
        other_titles=len(other_titles),
    )
    result = dict(flow=dict(flow), **select.report(fresh))
    del index, queries, library, mu_train, mu
    if len(fresh) < 48:
        s.finish(
            "population",
            t,
            b,
            qualification=False,
            verified=True,
            development=result,
            prior=history,
        )
        return
    current = select.observed(fresh)
    no_repeat = (old_training[0], current[1], current[2])
    filters = [no_repeat, older, panel, current]
    train = Counter()
    unused = old_titles | devnames | other_titles
    rows = select.accepted(acquire.documents("train"), train, guard, unused, filters)
    raw = list(select.pairs(checked_pairs(rows, used, train), "train", 12288))
    lessons = [pair for pair in raw if permit(pair)]
    print("lessons", len(lessons), len(raw), dict(train), flush=True)
    assert not inventory(lessons) & unused
    ids = set()
    for group in lessons:
        assert group[0]["relation"] == group[1]["relation"]
        for r in group:
            assert not practice.blocked(r, filters)
            assert r["id"] not in used and r["id"] not in ids
            ids.add(r["id"])
    files, metrics = paint(fresh, press)
    files[TRAIN] = c.rows(s.W / TRAIN, lessons)
    assert list(s.rows(dict(files=files), TRAIN)) == lessons
    for name in files:
        s.file(dict(files=files), name)
    s.finish(
        "population",
        t,
        b,
        verified=True,
        qualification=len(lessons) >= 4096,
        prior=history,
        files=files,
        earlier=s.PRIOR_INPUTS,
        development={**result, **metrics},
        training=dict(
            flow=dict(train),
            candidates=len(raw),
            cross_removed=len(raw) - len(lessons),
            **select.report(lessons),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
