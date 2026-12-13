"""Reserve anonymous single-drawing questions. Release only hashes, totals and costs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
from io import BytesIO
import base64
import sys
import unicodedata

import numpy as np
import orjson
from PIL import Image
from radial.glyph_sign import CATEGORIES
from radial.stream_edition import portfolio, CAPTIONS
from radial.stream_folio import Glyph, png
from radial.stream_shelf import normalized
from research import stream_heritage as ink
from research import stream_illustrated_panel as illustrated
from research import stream_dialogue_data as training
from research import stream_dialogue_panel as written
from research import stream_open_sign_data as eyes
from research.stream_legend import sha, read, write
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt

OUT = eyes.OUT / "lookup"
LOCAL = eyes.LOCAL / "lookup"
REPORT = OUT / "selection.json"
PLAN = OUT / "design.md"
PIN = "0f8fea3608e7b683670ef0e5d21dff183979cba05a93fb3cc5a036bf85b8e11d"
TRAIN = "35520bd7aa3690ed6e308d1dee502ee7e515151f06af17c12055943008c94512"
OPEN = "60fa962872b15c8f9781e21e5032b13dba5f1958e51532788ae8f6a04922dfac"
ASK, KEY = LOCAL / "questions.json", LOCAL / "references.json"
TAGS = ("outside", "typed", "other")
PROMPTS = (
    (
        "What character is in my picture? Please give its current spelling and tone-marked pinyin. Show one {a} picture and then one {b} picture. Quote an English explanation of the origin with its reference number.",
        "Can you identify this form? Include the modern character, pinyin with tone and two historical examples in order, {a} followed by {b}. Add an English source quotation on the character's formation and the source number.",
        "I want to trace this sign. Show me its modern character with the pronunciation in marked pinyin, one image each of {a} and {b}, in that order, and a numbered English quotation about its construction.",
        "Which Chinese character is this? Give its spelling today and pinyin with the tone. Put a {a} image first and a {b} image second. Include a quotation on its origin in English with a numbered citation.",
    ),
    (
        "图里是什么字？写一下今天的字形和带声调的拼音，依次展示{a}和{b}的原图各一张。再摘录英文的构形说明，标出文献编号。",
        "我想认一下这张图。给出本字、带调拼音和一条有来源编号的英文字源原文。配两幅图，{a}在前，{b}在后。",
        "请认读图上的字，给我现代写法和标调拼音。先贴一张{a}，再贴一张{b}。请用英文引录造字依据，附参考资料的编号。",
        "这幅图里的字怎么读？帮我写出这个字和带调拼音，配上{a}、{b}的图片各一件，按此顺序。摘录它的英文来历并注明来源编号。",
    ),
)


def bindings():
    if not __debug__ or sha(PLAN) != PIN:
        raise ValueError("Wrong plan")
    assert sha(written.REPORT) == training.PANEL and sha(training.SOURCE) == TRAIN
    assert sha(eyes.REPORT) == OPEN
    illustrated.validate(written.edition.PINS[illustrated.PANEL])
    written.bindings()
    raw = read(ink.TEMP)["files"]
    for f in ("test.bits", "test.jsonl", "alphabet.json"):
        assert sha(ink.TARGET / f) == raw[f]
    return {
        str(k): sha(k)
        for k in (
            PLAN,
            written.REPORT,
            training.SOURCE,
            eyes.REPORT,
            illustrated.PANEL,
            ink.TEMP,
            Path("research/stream_drawing_questions.py"),
            Path("research/stream_dialogue_panel.py"),
            Path("research/stream_edition_data.py"),
            Path("radial/stream_edition.py"),
            Path("radial/stream_folio.py"),
            Path("radial/stream_shelf.py"),
        )
    }


def study_writers(shelf):
    training.authenticated(TRAIN)
    eyes.verify(OPEN)
    assert sha(written.PRIOR) == read(written.edition.CORPUS)["archive"][written.PRIOR.name]
    families = []
    rgba = set(read(training.MEM / "keys.json"))
    for line in written.PRIOR.open("rb"):
        x = orjson.loads(line)
        families.append(x["group"])
        rgba.update(d for _, d, _ in x["images"])
    assert len(families) == 93450
    inkset = set()
    for src in [training.MEM / "ink.npy", written.edition.DIR / "fit.ink.npy"]:
        inkset.update(h(tile.tobytes()) for tile in np.load(src, mmap_mode="r", allow_pickle=False))
    rows = np.load(training.MEM / "index.npy", allow_pickle=False)
    charts = {
        j: orjson.loads(line)[1]
        for j, line in enumerate((training.m.DIRECTORY / "fit.jsonl").open("rb"))
        if line.startswith(b'["chart-')
    }
    seen = set()
    for r in rows:
        task = training.TASKS[int(r["task"])]
        i = int(r["row"])
        if task in written.edition.TASKS:
            seen.add(families[i])
        if task == "stages":
            page = shelf.lookup(charts[i])
            if page:
                seen.add(page.group)
    return set(families), seen, rgba, inkset


def stage_pair(r, images):
    names = [(j, m["stage"]) for j, m in enumerate(images) if m["stage"] != CATEGORIES[r["stage"]]]
    return [j for j, k in sorted(names, key=lambda v: h("ink-book/845002/" + r["sha"] + "/" + v[1]))[:2]]


def ask(index, images, pair):
    order = pair[::-1] if index % 2 else pair
    rows = []
    for z in range(2):
        use = order[::-1] if z else order
        x, y = (CAPTIONS[images[k]["stage"]][z] for k in use)
        text = PROMPTS[z][(index + z) % 4].format(a=x, b=y)
        rows.append((text, use))
    return rows


def donors(selections):
    if len(selections) < 2:
        raise ValueError("Need distinct groups")
    stages = [x["stage"] for x in selections]
    out = []
    for j, s in enumerate(stages):
        options = [(j + d) % len(stages) for d in range(1, len(stages))]
        out.append(next((k for k in options if stages[k] == s), options[0]))
    return out


def decoded(row):
    raw = base64.b64decode(row["png"], validate=True)
    assert h(raw) == row["source"]
    with Image.open(BytesIO(raw)) as im:
        assert im.mode == "L" and im.format == "PNG" and not im.info
        cell = Glyph.from_image(im)
    assert cell.digest == row["glyph"] and cell.text is None
    return cell


def enrol():
    banned, earlier, missing = written.protect.excluded()
    older = read(illustrated.OMIT)
    banned.update(older["families"])
    typed = {a["record"] for a in read(written.REPORT)["panel"]}
    earlier.update(v["sha"] for p in read(written.REPORT)["panel"] for v in p["queries"])
    counts = Counter()
    pool = []
    with written.reader() as shelf, (ink.TARGET / "test.bits").open("rb") as port:
        old, updated, fit, planes = study_writers(shelf)
        fit.update(older["images"])
        for i, r in enumerate(ink.roster("test")):
            counts["queries"] += 1
            c = r["c"]
            if (
                r["stage"] < 0
                or len(c) != 1
                or not c.isprintable()
                or normalized(c) != c
                or unicodedata.normalize("NFKC", c) != c
                or h(c) in missing
            ):
                continue
            p = shelf.lookup(c)
            if not p or p.head != c or p.group in banned:
                continue
            counts["stable"] += 1
            images = portfolio(p)
            pair = stage_pair(r, images)
            if len(pair) < 2:
                continue
            counts["periods"] += 1
            tone, fact, _ = written.edition.references(p)
            if not tone or not fact or fact.field == "hint":
                continue
            counts["references"] += 1
            rank = h("ink-book/845001/" + r["sha"])
            tier = 1 if h(p.text()) in typed else 0 if p.group not in old else 2
            pool.append((tier, rank, i, r, p.group))
        counts["unique_eligible_groups"] = len({e[-1] for e in pool})
        occupied = set()
        used = set()
        material = set()
        questions = []
        labels = []
        ranks = []
        eligible = Counter()
        for tier, rank, i, r, group in sorted(pool):
            if group in occupied:
                continue
            c = r["c"]
            p = shelf.lookup(c)
            assert p.group == group
            images = portfolio(p)
            pair = stage_pair(r, images)
            prompts = ask(len(labels), images, pair)
            if any(c in q or h(q) in earlier for q, _ in prompts):
                counts["question_contains_head_or_reused"] += 1
                continue
            original = ink.original(port, r)
            cell = Glyph.from_image(original)
            key = written.plane(cell)
            if cell.digest in fit or key in planes:
                counts["query_used"] += 1
                continue
            gallery = written.views(shelf, images)
            allink = [cell, *gallery]
            ids = [v.digest for v in allink]
            marks = [written.plane(v) for v in allink]
            if (
                len(set(ids)) != len(ids)
                or len(set(marks)) != len(marks)
                or used.intersection(ids)
                or material.intersection(marks)
            ):
                counts["collision"] += 1
                continue
            occupied.add(group)
            used.update(ids)
            material.update(marks)
            eligible[TAGS[tier]] += 1
            if len(labels) >= 256:
                continue
            j = len(labels)
            payload = png(original)
            q = dict(
                index=j,
                source=h(payload),
                png=base64.b64encode(payload).decode(),
                glyph=cell.digest,
                questions=[q for q, _ in prompts],
            )
            assert decoded(q) == cell
            tone, fact, _ = written.edition.references(p)
            spec = dict(
                index=j,
                family=group,
                head=c,
                row=i,
                stage=r["stage"],
                record=h(p.text()),
                source=r["source"],
                shape=r["sha"],
                images=ids[1:],
                order=prompts[0][1],
                pronunciation=tone.text,
                statement=fact.quote(),
                field=fact.field,
                typed=h(p.text()) in typed,
                prior=group in old,
                partner=group in updated,
                repeated_image=any(v in fit for v in ids[1:]),
                stratum=TAGS[tier],
            )
            if spec["typed"]:
                assert not spec["partner"]
            labels.append(spec)
            questions.append(q)
            ranks.append(
                dict(index=j, rank=rank, image=q["source"], questions=[h(t) for t in q["questions"]])
            )
    assert counts["queries"] == 13701 and len(occupied) == sum(eligible.values())
    links = donors(labels)
    for i, donor in enumerate(links):
        questions[i]["donor"] = donor
        ranks[i]["donor"] = donor
        counts["different_period_donor"] += int(labels[i]["stage"] != labels[donor]["stage"])
    overview = {
        f: dict(Counter(row[f] for row in labels))
        for f in ("stratum", "source", "field", "prior", "partner", "typed", "repeated_image")
    }
    return (
        questions,
        labels,
        ranks,
        dict(counts=counts, eligible=eligible, enrolled=len(labels), breakdown=overview),
    )


def requests(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Need the panel digest")
    meta = read(REPORT)
    assert meta["bindings"] == bindings() and meta["questions"] == sha(ASK)
    rows = read(ASK)
    assert len(rows) == meta["enrolled"] == len(meta["ranks"])
    for i, (r, m) in enumerate(zip(rows, meta["ranks"], strict=True)):
        assert (
            m["index"] == r["index"] == i and m["donor"] == r["donor"] != i and r["source"] == m["image"]
        )
        assert [h(q) for q in r["questions"]] == m["questions"] and len(m["questions"]) == 2
        decoded(r)
    return rows


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert pin == PIN and not any(x.exists() for x in (REPORT, ASK, KEY))
    b = bindings()
    inputs, labels, ranks, summary = enrol()
    write(ASK, inputs)
    write(KEY, labels)
    write(
        REPORT,
        dict(
            bindings=b,
            questions=sha(ASK),
            references=sha(KEY),
            ranks=ranks,
            **summary,
            cost=receipt(cg, start),
        ),
    )
    assert requests(sha(REPORT)) == inputs
    print(sha(REPORT), summary, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
