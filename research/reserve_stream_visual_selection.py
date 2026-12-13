"""Source-only MLQA reservations with linked multilingual family exclusions."""

from __future__ import annotations
from collections import Counter, defaultdict
from itertools import combinations
import sys
from time import perf_counter

from research import stream_held as auth
from research import stream_reply_roster as prior
from research import marks_stream_visual_selection as marks
from research.stream_choice_roster import digest
from research.stream_exam_kit import load_rows
from research.stream_legend import ROOT, EVIDENCE, read, write, sha
from research.emit_stream_inline import cpu, receipt

OUT = EVIDENCE / "visual-selection"
HERE = ROOT / "visual-selection"
REPORT = OUT / "panel.json"
DESIGN = OUT / "design.md"
USED = "000cb567e79794fe71b2ca89e5270b9ab7d961d01bafe2431b988ceb43b61319"
SPEC = "55564221df5722cb2993c5a05d2f5d0aeec7488afc1b51a33947ce089a179369"
PROMPTS = HERE / "input.json"
KEY = HERE / "references.json"
LANGS = ("zh", "en")
MAXIMUM = 960
PRIOR = 256
WANTED = 96
TRACKED = (
    DESIGN,
    prior.ROSTER,
    auth.LOCK,
    "research/stream_held.py",
    "research/stream_reply_roster.py",
    "research/stream_choice_roster.py",
    "research/marks_stream_visual_selection.py",
    "research/reserve_stream_visual_selection.py",
)
FRESH = "new"
PREVIOUS = "repeat"


def pins():
    assert __debug__ and sha(DESIGN) == SPEC and sha(prior.ROSTER) == USED
    assert (
        sha(auth.LOCK) == prior.RESERVATION
        and sha(auth.MLQA) == read(auth.LOCK)["files"]["data/raw/mlqa/MLQA_V1.zip"]
    )
    header = read(prior.ROSTER)
    assert header["pins"] == prior.pins() and header["questions"] == sha(prior.RAW_STIMULI)
    return {str(k): sha(k) for k in TRACKED}


def original():
    num = read(prior.ROSTER)
    used = {k: defaultdict(list) for k in LANGS}
    for r in load_rows(prior.RAW_STIMULI, num["questions"]):
        if r["task"] == "mlqa" and r["mode"] == "intact":
            assert "answers" not in r
            used[r["language"]][r["index"]].append(r)
    for group in used.values():
        assert sorted(group) == list(range(PRIOR))
        assert all(len(v) == 2 and [x["slot"] for x in v] == [0, 1] for v in group.values())
    return used


class Families:
    def __init__(self):
        self.parent = {}

    def root(self, x):
        p = self.parent
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def link(self, x, y):
        a, b = self.root(x), self.root(y)
        self.parent[max(a, b)] = min(a, b)


def visible(v, face):
    return (
        bool(auth.norm(v))
        and "\ufffc" not in v
        and all((c.isprintable() or c in "\t\n") and face.cell(c) is not None for c in set(v))
    )


def item(codec, face, context, question, lang, key):
    wording = question["question"]
    ids, lost = prior.chat_ids(prior.reading(context, wording, lang), codec, "native", 48)
    if lost or len(ids) + 48 > 1024 or len(context) + len(wording) > MAXIMUM:
        return "length"
    if not visible(wording, face):
        return "question_font"
    for view in ("typed", "mixed"):
        n = 6
        for text in (context, wording):
            if view == "typed":
                n += len(codec.encode(text))
            else:
                parts = "".join("\ufffc" if marks.mixed(key, c) else c for c in text).split("\ufffc")
                n += sum(len(codec.encode(v)) for v in parts) + len(parts) - 1
        if n > 1024:
            return "stream_length"
    values = prior.forms(question, context, True)
    if not values or any(len(a) > 96 or not auth.norm(a) for a in values):
        return "answer_width"
    return dict(id=question["id"], question=wording, answers=list(values))


def admit(context, qs, lang, codec, face, key, excluded, reason):
    oldtext, oldquestion = excluded
    if not auth.norm(context) or auth.norm(context) in oldtext:
        reason["paragraph"] += 1
        return
    if len(qs) < 2 or len(context) > MAXIMUM:
        reason["short_or_long"] += 1
        return
    if not visible(context, face):
        reason["font"] += 1
        return
    ok = []
    for q in qs:
        name = auth.norm(q["question"])
        if not name or name in oldquestion:
            reason["question"] += 1
            continue
        record = item(codec, face, context, q, lang, key)
        if isinstance(record, str):
            reason[record] += 1
            continue
        ok.append(record)
    for a, b in combinations(ok, 2):
        if (
            a["id"] != b["id"]
            and auth.norm(a["question"]) != auth.norm(b["question"])
            and prior.unique(a["answers"], b["answers"])
        ):
            return [a, b]
    reason["no_pair"] += 1


def record(lang, title, context, pair, parent, track):
    return dict(
        language=lang,
        title=title,
        article=marks.digest(title),
        key=digest(("select", lang, title)),
        family=marks.digest(parent),
        context=context,
        questions=pair,
        track=track,
    )


def prepare(codec, face):
    block, passages, queries = prior.screening()
    archive = original()
    old = set()
    oldids = set()
    for lang, groups in archive.items():
        for questions in groups.values():
            old.add(questions[0]["article"])
            passages.add(auth.norm(questions[0]["source"]))
            queries.update(auth.norm(q["question"]) for q in questions)
            oldids.update(q["article_id"] for q in questions)
    assert len(oldids) >= 2 * PRIOR
    families = Families()
    raw = {k: auth.exam("mlqa-" + k) for k in LANGS}
    pointer = {}
    which = {}
    for lang, docs in raw.items():
        for doc in docs:
            title = auth.norm(doc["title"])
            if not title:
                continue
            for para in doc["paragraphs"]:
                for q in para["qas"]:
                    key = q["id"]
                    families.link(title, pointer.setdefault(key, title))
                    if key in oldids:
                        which[lang, key] = (title, para["context"], q)
    forbidden = {families.root(t) for t in block | old if t}
    assert all(families.root(pointer[k]) in forbidden for k in oldids)
    frozen = set(forbidden)
    seen = set()
    summary = {}
    final = []
    for lang in LANGS:
        counts = Counter()
        options = {}
        for doc in raw[lang]:
            title = auth.norm(doc["title"])
            root = families.root(title)
            if not title or root in forbidden or root in options:
                counts["blocked" if root in frozen else "linked"] += 1
                continue
            key = digest(("select", lang, title))
            for paragraph in doc["paragraphs"]:
                text = paragraph["context"]
                v = admit(text, paragraph["qas"], lang, codec, face, key, (passages, queries), counts)
                if v:
                    options[root] = record(lang, title, text, v, root, FRESH)
                    break
        size = 0
        ranks = sorted(
            options, key=lambda x: marks.digest("surface-evidence/849101/" + options[x]["title"])
        )
        for root in ranks:
            entry = options[root]
            inputs = entry["questions"]
            p = auth.norm(entry["context"])
            q = {auth.norm(w["question"]) for w in inputs}
            ids = {w["id"] for w in inputs}
            if p in passages or q & queries or ids & (oldids | seen):
                counts["repeat"] += 1
                continue
            assert root not in forbidden
            final.append(entry)
            forbidden.add(root)
            passages.add(p)
            queries.update(q)
            seen.update(ids)
            size += 1
            if size == WANTED:
                break
        summary[lang] = dict(covered=size >= 32, count=size, counts=dict(counts), eligible=len(options))
    assert len({e["family"] for e in final}) == len(final)
    for lang in LANGS:
        repeats = 0
        rejected = Counter()
        for j in range(PRIOR):
            pair = archive[lang][j]
            title, text = pair[0]["article"], pair[0]["source"]
            if not visible(text, face):
                rejected["font"] += 1
                continue
            results = []
            for q in pair:
                literal, original_text, old = which[lang, q["article_id"]]
                assert literal == title and original_text == text and old["question"] == q["question"]
                example = item(codec, face, text, old, lang, digest(("select", lang, title)))
                if isinstance(example, str):
                    rejected[example] += 1
                    break
                results.append(example)
            if len(results) == 2:
                assert families.root(title) in frozen
                final.append(record(lang, title, text, results, families.root(title), PREVIOUS))
                repeats += 1
        summary[lang].update(earlier=repeats, earlier_removed=dict(rejected))
    return final, summary


def redact(all_rows):
    positions = []
    answers = []
    addresses = []
    for i, r in enumerate(all_rows):
        article = dict(
            index=i,
            language=r["language"],
            track=r["track"],
            key=r["key"],
            article=r["article"],
            family=r["family"],
            passage=marks.digest(r["context"]),
            length=len(r["context"]),
            ids=[q["id"] for q in r["questions"]],
            queries=[marks.digest(q["question"]) for q in r["questions"]],
        )
        addresses.append(article)
        positions.append(
            dict(**article, context=r["context"], questions=[q["question"] for q in r["questions"]])
        )
        answers.append(dict(index=i, labels=[q["answers"] for q in r["questions"]]))
    return addresses, positions, answers


def inputs(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Need an external source digest")
    release = read(REPORT)
    assert release["bindings"] == pins() and sha(PROMPTS) == release["prompts"]
    rows = read(PROMPTS)
    for i, (r, k) in enumerate(zip(rows, release["roster"], strict=True)):
        assert r["index"] == i and all(r[m] == v for m, v in k.items())
        assert r["passage"] == marks.digest(r["context"]) and len(r["context"]) == r["length"]
        assert r["queries"] == [marks.digest(t) for t in r["questions"]]
        assert "labels" not in r and len(r["ids"]) == 2
    return rows


def main(expected):
    t = perf_counter()
    cg = cpu()
    assert expected == SPEC and not any(f.exists() for f in (REPORT, KEY, PROMPTS))
    bindings = pins()
    prior.audit_sources()
    rows, totals = prepare(prior.native_codec(), marks.Face("eval"))
    address, positions, answers = redact(rows)
    assert pins() == bindings and rows
    write(PROMPTS, positions)
    write(KEY, answers)
    write(
        REPORT,
        dict(
            bindings=bindings,
            summary=totals,
            roster=address,
            font=marks.REGULAR[1],
            prompts=sha(PROMPTS),
            references=sha(KEY),
            cost=receipt(cg, t),
        ),
    )
    print("sealed", sha(REPORT), totals, receipt(cg, t), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
