"""Enroll further pages, excluding the preceding two cohorts at native and optical resolution."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter
import sys
import unicodedata

from radial.stream_edition import portfolio
from radial.stream_dialogue_binding import image
from research import stream_written_cases as plan, stream_shelf as shelf, stream_dialogue_panel as panel
from research import enroll_ilm_singles as earlier
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows

h = panel.h
BASE = earlier.BASE / "refinement"
LOCAL = earlier.LOCAL / "refinement"
PROTOCOL = "79a951211b8318e060b365c7c8591b4e5402fa031cdd16ee847e9bb6a855344c"
PAST = "8590b2d9adac4c14046c039d6e94b40b8b35da6c0292b6b9f548d61e6eed915b"
REG = BASE / "panel.json"
PROMPTS = LOCAL / "prompts.jsonl.gz"
LABELS = LOCAL / "key.jsonl.gz"
SPLITS, LAYOUTS = earlier.SPLITS, earlier.LAYOUTS
Edition, render, project = earlier.Edition, earlier.render, earlier.project
unpack = earlier.unpack


def required(pin=PROTOCOL):
    if not __debug__ or pin != PROTOCOL or sha(BASE / "protocol.md") != pin:
        raise ValueError("Need prospective study")
    return dict(study=pin, earlier=earlier.authorize(PAST)["bindings"], past=PAST, script=sha(__file__))


def exposures():
    seen = earlier.exposures()
    _, q, groups, heads, _, _, pictures, planes = seen
    doc = earlier.authorize(PAST)
    for key, item in zip(load_rows(earlier.LABELS, doc["labels"]), doc["cases"], strict=True):
        assert item["family"] == h(key["family"]) and item["pictures"] == key["images"]
        groups.add(key["family"])
        heads.add(key["head"])
        pictures.update(key["images"])
        planes.update(key["planes"])
        q.update(r["question"] for r in item["questions"])
    return seen


def build(src, book, seen, used, counts):
    groups, questions, blocked, heads, fit, planes, old, prior = seen
    used_families, used_raw, used_plane = used

    def rank(head):
        return h("ilm/hand/8125236/" + book.part + "/" + head)

    choices = []
    accepted = 0
    for head in sorted(book.inventory, key=rank):
        counts["heads"] += 1
        if (
            len(head) != 1
            or head in heads
            or not head.isprintable()
            or unicodedata.normalize("NFKC", head) != head
        ):
            continue
        page = book.fit.lookup(head)
        if page is None or page.head != head or page.group in blocked or page.group in used_families:
            continue
        if int(h("family/8125235/" + page.group), 16) % 2 != SPLITS.index(book.part):
            continue
        counts["assigned"] += 1
        tone, origin, _ = panel.edition.references(page)
        if tone is None or origin is None:
            continue
        counts["source"] += 1
        picks = {}
        for r in book.inventory[head]:
            if r["stage"] in picks:
                continue
            g = image(book, r)
            if g.digest in fit or panel.plane(g) in planes:
                counts["repeated_fit"] += 1
                continue
            if g.digest in old or panel.plane(g) in prior:
                counts["repeated_previous"] += 1
                continue
            picks[r["stage"]] = r
        if not picks:
            continue
        preferred = len(picks)
        for r in portfolio(page):
            picks.setdefault(r["stage"], r)
        if len(picks) < 2:
            continue
        page = replace(page, pictures=tuple(picks.values()))
        items = portfolio(page)
        assert len(items) == len(picks)
        order = sorted(range(len(items)), key=lambda i: (not bool(items[i].get("part")), i))[:2]
        current = [i for i in order if items[i].get("part")]
        assert len(current) == min(2, preferred)
        views = panel.views(book, items)
        img = [v.digest for v in views]
        variants = list(map(panel.plane, views))
        if (
            len(set(img)) != len(img)
            or len(set(variants)) != len(img)
            or old.intersection(img)
            or prior.intersection(variants)
        ):
            counts["collision"] += 1
            continue
        if used_plane.intersection(variants) or used_raw.intersection(img):
            counts["shared"] += 1
            continue
        assert not fit.intersection(img[i] for i in current) and not planes.intersection(
            variants[i] for i in current
        )
        if accepted >= 256:
            counts["beyond"] += 1
            continue
        packet = render(src, book, page, order, book.part, accepted)
        assert not questions.intersection(q["question"] for q in packet["questions"])
        key = dict(
            split=book.part,
            ordinal=accepted,
            family=page.group,
            record=h(page.text()),
            head=head,
            pronunciation=tone.text,
            statement=origin.quote(),
            order=order,
            new=len(current),
            fit=page.group in groups,
            images=img,
            planes=variants,
            items=list(items),
        )
        choices.append((packet, key))
        accepted += 1
        used_raw.update(img)
        used_plane.update(variants)
        used_families.add(page.group)
        counts.update(
            retained=1, both_new=int(len(current) == 2), group_in_training=int(key["fit"]), requests=4
        )
        for i in current:
            counts["requested_" + items[i]["source"]] += 1
    return choices


def authorize(pin):
    if not __debug__ or sha(REG) != pin:
        raise ValueError("Verify reservation first")
    doc = read(REG)
    if required() != doc["bindings"] or sha(PROMPTS) != doc["prompts"]:
        raise ValueError("Inputs or code changed")
    return doc


def requests(pin):
    doc = authorize(pin)
    for r, p in zip(load_rows(PROMPTS, doc["prompts"]), doc["cases"], strict=True):
        assert (r["split"], r["ordinal"]) == (p["split"], p["ordinal"])
        yield r


def main(protocol):
    start = perf_counter()
    root = cpu()
    if any(f.exists() for f in (PROMPTS, LABELS, REG)):
        raise FileExistsError("Reserved")
    bindings = required(protocol)
    src = plan.Sources()
    seen = exposures()
    used = (set(), set(), set())
    cases = []
    counts = {}
    with ExitStack() as stack:
        store = stack.enter_context(shelf.reader())
        for part in SPLITS:
            stats = Counter()
            volume = Edition(part, store, stack)
            cases.extend(build(src, volume, seen, used, stats))
            counts[part] = dict(stats)
            print(part, stats, flush=True)
    _, q, groups, heads, _, _, pictures, planes = seen
    allq = [v["question"] for x, _ in cases for v in x["questions"]]
    assert not q.intersection(allq) and len(set(allq)) == len(allq)
    for name, denied, multi in [
        ("family", groups, False),
        ("head", heads, False),
        ("images", pictures, True),
        ("planes", planes, True),
    ]:
        values = [v for _, k in cases for v in (k[name] if multi else [k[name]])]
        assert not denied.intersection(values) and len(values) == len(set(values))
    a = save_rows(PROMPTS, (x for x, _ in cases))
    b = save_rows(LABELS, (k for _, k in cases))
    assert list(zip(load_rows(PROMPTS, a), load_rows(LABELS, b), strict=True)) == cases
    eligible = all(counts[p].get("retained", 0) >= 128 for p in SPLITS)
    cost = receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        REG,
        dict(
            bindings=bindings,
            counts=counts,
            prompts=a,
            labels=b,
            cases=[project(x, k) for x, k in cases],
            qualified=eligible,
            cost=cost,
        ),
    )
    print(sha(REG), eligible, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
