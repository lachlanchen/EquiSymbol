"""Reproduce the exposure flags with literal window sets. Reopen labelled sites only after inference."""

from __future__ import annotations
import sys
from collections import Counter, defaultdict
from time import perf_counter
from hashlib import blake2b

from radial.stream_codec import StreamCodec, START, ASSISTANT, USER, END, SOURCE, PICTURE
from radial.stream_dialogue import ID_MASK
from research import (
    screen_stream_votes as first,
    recount_stream_votes as second,
    stream_filter,
    emit_stream_votes as run,
)
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows

data = first.pool
src = data.src
twin = src.twin
norm = first.norm
HERE = "research/audit_stream_votes.py"
EXPOSURE = data.PUBLIC / "screen-audit.json"
REPORT = data.PUBLIC / "verification.json"


def areas(docs):
    """Build a sparse graph via edges to previous owners, then take connected components."""
    neighbors = defaultdict(set)
    owner = {}
    n = 0
    for i, (d, p, j, para, q) in enumerate(data.coordinates(docs)):
        key = norm(para["context"])
        t = norm(q["question"])
        keys = [("para", d, p), ("id", q["id"]), ("query", t), ("whole", key)]
        keys.extend(("run", key[z : z + 64]) for z in range(len(key) - 63))
        for k in keys:
            if k[-1] is None or k[-1] == "":
                continue
            last = owner.get(k, i)
            neighbors[i].add(last)
            neighbors[last].add(i)
            owner[k] = i
        n += 1
    root = {}
    for i in range(n):
        seen = []
        if i not in root:
            seen.append(i)
        while seen:
            j = seen.pop()
            if j in root:
                continue
            root[j] = i
            seen.extend(neighbors[j] - root.keys())
    return root


def group_scan(original, expanded):
    docs = data.raw("baidu")
    groups = areas(docs)
    assert len(set(groups.values())) == original["scope"]["components"]
    assert all(groups[row["ordinal"]] == row["group"] for row in expanded)
    assert len({row["group"] for row in expanded}) == len(expanded)
    return [
        (
            docs[0]["paragraphs"][r["ordinal"]]["qas"][0]["question"],
            docs[0]["paragraphs"][r["ordinal"]]["context"],
        )
        for r in expanded
    ]


def turns(codec, name, part):
    folder = first.ROOT / name
    records = first.chats.read_index(folder, part)
    tape = first.chats.read_tokens(folder, part)
    offset = 0
    for row in records:
        n = int(row["n"])
        assert offset == int(row["offset"])
        ids = (tape[offset : offset + n] & ID_MASK).tolist()
        assert ids[0] == START and ids[-1] == END and ids.count(ASSISTANT) == 1
        pos = ids.index(ASSISTANT)
        begin = 1
        pieces = []
        for end in (i for i in range(1, pos) if ids[i] == END):
            assert ids[begin] in (USER, SOURCE, PICTURE)
            pieces.append(codec.decode(ids[begin + 1 : end]))
            begin = end + 1
        assert begin == pos and pieces
        yield bytes(row["family"]), pieces
        offset += n
    assert offset == len(tape)


class Windows:
    def __init__(self, forms):
        self.q = defaultdict(set)
        self.body = defaultdict(set)
        self.group = defaultdict(set)
        self.window = defaultdict(set)
        for i, (ask, page) in enumerate(forms):
            query = norm(ask)
            t = norm(page)
            self.q[query].add(i)
            self.body[t].add(i)
            self.group[blake2b(query.encode(), digest_size=16, person=b"EqChat-1").digest()].add(i)
            for j in range(len(t) - 63):
                self.window[t[j : j + 64]].add(i)
        keys = self.words = list(self.q.keys() | self.body.keys())
        self.engine = stream_filter.aho.BytesAhoCorasick(
            [k.encode() for k in keys], implementation=stream_filter.aho.Implementation.ContiguousNFA
        )

    def mark(self, t, done):
        for j in range(len(t) - 63):
            v = self.window.get(t[j : j + 64])
            if v:
                done.update(v)

    def plain(self, rows):
        q, p, span = set(), set(), set()
        count = Counter()
        for para in rows:
            count["passages"] += 1
            for qa in para["qas"]:
                count["questions"] += 1
                q.update(self.q.get(norm(qa["question"]), ()))
            t = norm(para["context"])
            p.update(self.body.get(t, ()))
            self.mark(t, span)
        return dict(question=q, passage=p, run=span), count

    def packed(self, rows):
        q, p, span, groups = set(), set(), set(), set()
        count = Counter()
        for fam, items in rows:
            count["episodes"] += 1
            groups.update(self.group.get(fam, ()))
            for s in items:
                count["fields"] += 1
                t = norm(s)
                for k, _, _ in self.engine.find_matches_as_indexes(t.encode(), overlapping=True):
                    word = self.words[k]
                    q.update(self.q.get(word, ()))
                    p.update(self.body.get(word, ()))
                self.mark(t, span)
        return dict(question=q, passage=p, run=span, family=groups), count


def membership(source, archive, check, rescan):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or EXPOSURE.exists() or sha(second.DOC) != rescan:
        raise ValueError("Require complete rescan and unopened output")
    other = read(second.DOC)
    assert other["primary"] == archive and other["source"] == source
    assert all(sha(f) == s for f, s in other["code"].items())
    previous = first.core.opened(archive, source)
    prior = first.released(check, source, archive)
    meta = read(first.REPORT)
    basis = data.signed(source)["parts"]["baidu"]
    rows = list(load_rows(data.LOCAL / "baidu/questions.gz", basis["files"]["questions.gz"]))
    originals = group_scan(basis, rows)
    assert originals == first.core.candidates(source)
    converted = twin.links.variants()
    reverse = {v: k for k, v in converted.items()}

    def flip(s):
        return "".join(converted.get(c, reverse.get(c, c)) for c in s)

    forms = originals + [(flip(q), flip(p)) for q, p in originals]
    assert forms == first.core.doubled(originals)
    n = len(originals)
    bad = set()
    checked = Counter()
    totals = 0

    def test(label, events, stats=None):
        nonlocal totals
        expected = prior["locations"][label]
        assert set(events) == set(expected)
        for tag, hits in events.items():
            assert sorted(hits) == expected[tag], (label, tag, len(hits))
            bad.update(i % n for i in hits)
            checked[label] += 1
            totals += len(forms)
        if stats:
            assert all(meta["checks"][label][k] == v for k, v in stats.items())
        print(label, len(bad), flush=True)

    for tag in ("used", "short"):
        test("language-" + tag, {tag: {i for i, b in enumerate(previous[tag]) if b}})
    old = stream_filter.FastReject()
    test(
        "other",
        dict(earlier={i for i, x in enumerate(forms) if any(old.check(s) is not None for s in x)}),
    )
    del old
    guard, _ = twin.protected()
    test(
        "reserved",
        dict(unavailable={i for i, x in enumerate(forms) if any(guard.overlaps(s) for s in x)}),
    )
    index = Windows(forms)
    for tag, docs in first.corpora(guard):
        test(tag, *index.plain(docs))
    codec = StreamCodec.load("models/glyph-stream/bytes.json")
    test("visual", *index.plain(first.lessons(guard, codec)))
    for source_kind in ("zhidao", "search"):
        for partition in ("fit", "dev"):
            test(
                source_kind + "-" + partition,
                *index.packed(turns(codec, "dureader-" + source_kind, partition)),
            )
    assert set(checked) == set(prior["locations"])
    assert prior["strict"] == [i not in bad for i in range(n)]
    result = dict(
        source=source,
        archive=archive,
        checks=check,
        rescan=rescan,
        dimensions=dict(checked),
        questions=n,
        strict=n - len(bad),
        binary_checks=totals,
        code={name: sha(name) for name in (HERE, "research/stream_filter.py")},
        cost=receipt(cg, t),
    )
    write(EXPOSURE, result)
    print("verified", sha(EXPOSURE), n - len(bad), totals, flush=True)


REFS = data.HERE / "verified-sites.gz"


def all_positions(page, terms):
    """Enumerate each possible visual start and use the original offset map."""
    starts = {a: i for i, a in enumerate(page.offsets)}
    locations = {}
    for term in set(terms):
        if not term:
            continue
        for i, x in enumerate(page.offsets[:-1]):
            if not page.text.startswith(term, x):
                continue
            y = starts.get(x + len(term))
            if y is None or y > i + 96:
                continue
            ink = page.cells.take(range(i, y))
            if all(g.rgba == bytes([255]) * len(g.rgba) for g in ink.cells):
                continue
            locations[i, y] = ink.fingerprint
            assert page.text[x : page.offsets[y]] == term
    return [[i, y, h] for (i, y), h in sorted(locations.items())]


def anonymous(report, rows):
    from contextlib import ExitStack
    from zipfile import ZipFile
    from hashlib import sha256
    from research import grade_stream_glance as original

    h = sha256()
    counts = Counter()
    tie = Counter()
    signatures = set()
    high = 0.0
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(run.DEST / "answers.zip", "r"))
        files = {k: stack.enter_context((run.DEST / f"{k}.logits").open("rb")) for k in run.ARMS}
        for i, (r, (s, q, p)) in enumerate(zip(rows, run.requests(), strict=True)):
            assert r == s | dict(scores=r["scores"], arms=r["arms"])
            h.update(bytes.fromhex(q.fingerprint) + bytes.fromhex(p.fingerprint))
            for k in run.ARMS:
                item = r["arms"][k]
                assert item["arm"] == k and item["picture"] == item["sha256"]
                n, m, d = original.check(archive, p, item, files, r)
                signatures.add(item["rgba"])
                high = max(high, d)
                counts["legal"] += n
                counts["answers"] += 1
                tie[k] += int(m > 1)
            if i % 1000 == 0:
                print("bands", i, counts["answers"], flush=True)
        assert all(not f.read(1) for f in files.values())
        assert (
            set(archive.namelist()) == signatures
            and len(archive.namelist()) == len(signatures) == report["unique"]
        )
    assert counts["legal"] == report["legal"] and counts["answers"] == report["answers"]
    assert h.hexdigest() == read(data.PUBLIC / "preflight.json")["queries"]["all_images"]
    return dict(**counts, distinct=len(signatures), ties=tie, max_probability_error=high)


def addresses(part, scope, painter, guard):
    base = data.LOCAL / part
    targets = list(load_rows(base / "targets.gz", scope["files"]["targets.gz"]))
    unlabelled = list(load_rows(base / "questions.gz", scope["files"]["questions.gz"]))
    docs = data.raw(part)
    groups = areas(docs) if part == "baidu" else None
    seen = set()
    i = 0
    shifts = Counter()
    last = None
    for ordinal, (a, b, c, para, qa) in enumerate(data.coordinates(docs)):
        q, p = qa["question"], para["context"]
        if not norm(q) or not norm(p) or any(guard.overlaps(v) for v in (q, p)):
            continue
        try:
            if last != (a, b):
                text = painter(p)
                last = (a, b)
            ask = painter(q)
        except (src.UnavailableOutline, ValueError):
            continue
        if len(ask.cells) + len(text.cells) > 960 or min(len(ask.cells), len(text.cells)) == 0:
            continue
        sites = all_positions(text, [v["text"] for v in qa["answers"]])
        if not sites:
            continue
        if groups is not None:
            group = groups[ordinal]
            if group in seen:
                continue
            seen.add(group)
        else:
            group = a
        row = unlabelled[i]
        label = targets[i]
        assert (
            row["index"] == label["index"] == i and row["ordinal"] == ordinal and row["group"] == group
        )
        assert row["source"] == [a, b, c]
        assert (ask.fingerprint, text.fingerprint) == (row["q_pixels"], row["p_pixels"])
        assert list(text.offsets) == label["offsets"] and sites == label["sites"]
        for v in qa["answers"]:
            if v["text"]:
                offset = v["answer_start"]
                shifts[
                    "absent"
                    if offset < 0
                    else "valid"
                    if p.startswith(v["text"], offset)
                    else "different"
                ] += 1
        yield dict(
            section=part,
            index=i,
            ordinal=ordinal,
            doc=group,
            paragraph=[a, b],
            q=ask.fingerprint,
            p=text.fingerprint,
            identity=twin.digest(qa["id"]),
            sites=sites,
        )
        i += 1
    assert i == len(unlabelled) == len(targets) == run.SECTIONS[part]
    assert shifts["valid"] == scope["scope"]["matched_starts"]
    assert shifts["absent"] + shifts["different"] == scope["scope"]["bad_starts"]


def verified(freeze, blocked):
    from research import grade_stream_glance as original
    from research.stream_exam_kit import save_rows

    cg = cpu()
    t = perf_counter()
    if REPORT.exists() or REFS.exists() or not blocked or sha(EXPOSURE) != blocked:
        raise ValueError("Require the independent overlap decision")
    report, rows = run.recorded(freeze)
    old = read(EXPOSURE)
    assert all(sha(k) == v for k, v in old["code"].items())
    pin = report["bindings"]
    assert (
        pin["checks"] == old["checks"]
        and pin["archive"] == old["archive"]
        and pin["source"] == old["source"]
    )
    tally = anonymous(report, rows)
    print("all scores verified", flush=True)
    painter = src.Shaper()
    guard, _ = twin.protected()
    assets = data.signed(run.SOURCE)
    labels = []
    for part in data.PARTS:
        labels.extend(addresses(part, assets["parts"][part], painter, guard))
        print(part, len(labels), flush=True)
    extra = run.base.extra
    assert (
        sha(extra.REPORT) == run.base.FRESH and sha(extra.RESPONSE) == read(extra.REPORT)["references"]
    )
    for row in read(extra.RESPONSE):
        if row["panel"] != "current":
            continue
        text = painter(row["text"])
        assert text.fingerprint == row["p_pixels"] and list(text.offsets) == row["offsets"]
        sites = all_positions(text, row["answers"])
        assert sites and {tuple(v[:2]) for v in sites} == {
            tuple(z) for a in row["answers"].values() for z in a
        }
        labels.append(
            dict(
                section="extra",
                index=row["index"],
                doc=row["group"],
                language=row["language"],
                q=row["q_pixels"],
                p=row["p_pixels"],
                sites=sites,
            )
        )
    assert len(rows) == 2 * len(labels)
    for label, observation, masked in zip(labels, rows[::2], rows[1::2], strict=True):
        for v in (observation, masked):
            assert (label["section"], label["index"], label["q"], label["p"]) == (
                v["section"],
                v["index"],
                v["q_pixels"],
                v["p_pixels"],
            )
    assert {r["identity"] for r in labels if r["section"] == "en"} <= {
        r["identity"] for r in labels if r["section"] == "zh"
    }
    counts = {
        section: sum(len(r["sites"]) for r in labels if r["section"] == section)
        for section in run.SECTIONS
    }
    save_rows(REFS, labels)
    score = dict(
        enrollment=run.SOURCE,
        freeze=freeze,
        screen=blocked,
        bands=tally,
        intervals=counts,
        questions=len(labels),
        private=sha(REFS),
        code={k: sha(k) for k in [HERE, *original.BOUND]},
        cost=receipt(cg, t),
    )
    write(REPORT, score)
    print("verified", sha(REPORT), tally, counts, flush=True)


if __name__ == "__main__":
    {"screen": membership, "verify": verified}[sys.argv[1]](*sys.argv[2:])
