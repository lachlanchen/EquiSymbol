"""Enroll whole printed word groups without looking at any model answer."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from itertools import combinations
from time import perf_counter
import json
import sys
import unicodedata
from zipfile import ZipFile

from radial.stream_shaping import Shaper, UnavailableOutline, versions
from research import reserve_stream_visual_selection as prior
from research.emit_stream_inline import cpu, receipt
from research.native_copy_data import source_file
from research.stream_legend import sha, read, write

auth = prior.auth
norm = auth.norm
PUBLIC = prior.EVIDENCE / "page-encoder/questions/scripts"
PRIVATE = prior.ROOT / "page-encoder/questions/scripts"
POLICY = PUBLIC / "protocol.md"
RULE = "b6ec83042da2ec7a67245d032100132e90fff5b61dd388f7909eb0b8cdae8c22"
LENS = "88123410c809c6963e2e229edb4083029f119b58dce4bb35c377d892d9f5dff9"
OLD = auth.ilm_root()
DIRECTIONAL = OLD / "artifacts/directional_reading_v1/confirmation.json"
TRANSFER = OLD / "artifacts/question_evidence_transfer_v1/mlqa.json"
PARENT = OLD / "references/evidence/directional_reading_v1/reservation.json"
FILES = {
    DIRECTIONAL: "b0122484b8aebfcbd7c62855dd1222b366a90730b52975b58c7d31eb445a0b0a",
    PARENT: "9aaf8c61aec3a9907547927fc91c774a3bab4a0ea3d82f154a34e06a8de075d0",
    TRANSFER: "eda0875e7794a45e11295c352bfab00e9f03b76c2b1d9beec2ac2e39adf75641",
    source_file("en", "train"): "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    source_file("zh", "train"): "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
    auth.MLQA: "246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8",
}
CODE = (
    "research/reserve_stream_shaped.py",
    "radial/stream_shaping.py",
    "radial/stream_folio.py",
    "research/native_copy_data.py",
    "research/reserve_stream_visual_selection.py",
    "research/stream_reply_roster.py",
    "research/stream_held.py",
)
LANGUAGES = ("ar", "de", "es", "hi", "vi")
SIZE = 47
SALT = "printed-script/families/v1"
OPTIONS = PRIVATE / "options.json"
SOLUTIONS = PRIVATE / "options.references.json"
CANDIDATES = PUBLIC / "candidates.json"


def signature(x):
    return sha256(
        json.dumps(x, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def bind(pin):
    if not __debug__ or pin != RULE or sha(POLICY) != RULE or sha(prior.REPORT) != LENS:
        raise ValueError("Authenticate the original experiment design")
    assert all(sha(p) == v for p, v in FILES.items())
    return dict(
        rule=RULE,
        archive={p.name: v for p, v in FILES.items()},
        previous=LENS,
        prior=prior.pins(),
        normalization=unicodedata.unidata_version,
        renderer=versions(),
        salt=SALT,
        scripts={p: sha(p) for p in CODE},
    )


def retain(char):
    if unicodedata.category(char)[0] not in "LMN":
        return 0
    folded = char.casefold()
    return ord(folded if len(folded) == 1 else char)


def retained(text):
    return [x for c in text if (x := retain(c))]


def link(family, first, docs):
    for doc in docs:
        t = norm(doc["title"])
        if not t:
            continue
        for para in doc["paragraphs"]:
            for q in para["qas"]:
                family.link(t, first.setdefault(q["id"], t))


def fold(docs, banned, passages, questions):
    for d in docs:
        banned.add(norm(d["title"]))
        for p in d["paragraphs"]:
            passages.add(norm(p["context"]))
            questions.update(norm(q["question"]) for q in p["qas"])


def denominators():
    banned, oldtext, oldq = prior.prior.screening()
    earlier = prior.inputs(LENS)
    used = {"bilingual": set(), "pictured": set(), "directional": set(), "translation": set()}
    for groups in prior.original().values():
        for pair in groups.values():
            for item in pair:
                banned.add(norm(item["article"]))
                oldtext.add(norm(item["source"]))
                oldq.add(norm(item["question"]))
                used["bilingual"].add(item["article_id"])
    for row in earlier:
        used["pictured"].update(row["ids"])
        oldtext.add(norm(row["context"]))
        oldq.update(norm(q) for q in row["questions"])
    for row in read(DIRECTIONAL):
        if row["task"].startswith("mlqa-"):
            used["directional"].add(row["source_id"])
            oldq.add(norm(row["q"]))
    for row in read(TRANSFER):
        for q in row["questions"]:
            used["translation"].add(q["id"])
    assert len(used["directional"]) == 384 and len(used["translation"]) == 412
    family = prior.Families()
    by_question = {}
    raw = {lang: auth.exam("mlqa-" + lang) for lang in (*LANGUAGES, "en", "zh")}
    for docs in raw.values():
        link(family, by_question, docs)
    test = set(by_question)
    with ZipFile(auth.MLQA) as f:
        for lang in ("en", "zh"):
            fold(read(source_file(lang, "train"))["data"], banned, oldtext, oldq)
            docs = json.loads(f.read(f"MLQA_V1/dev/dev-context-{lang}-question-{lang}.json"))["data"]
            link(family, by_question, docs)
            fold(docs, banned, oldtext, oldq)
    assert all(ids <= test for k, ids in used.items() if k != "translation")
    assert used["translation"].isdisjoint(test)
    ids = set.union(*used.values())
    banned.update(by_question[k] for k in ids)
    roots = {family.root(x) for x in banned if x}
    assert all(family.root(by_question[k]) in roots for k in ids)
    stats = dict(
        titles=len(banned),
        paragraphs=len(oldtext),
        questions=len(oldq),
        prior_ids={k: len(v) for k, v in used.items()},
        distinct_ids=len(ids),
        components=len({family.root(t) for t in by_question.values()}),
        blocked_components=len({family.root(t) for t in by_question.values()} & roots),
        test_ids=len(test),
        diagnostic_rows=len(earlier),
    )
    return raw, family, roots, oldtext, oldq, stats


def occurrences(visible, form):
    places = []
    at = visible.text.find(form)
    while at != -1:
        pos = visible.locate(at, at + len(form))
        if pos and pos[1] - pos[0] <= 96:
            cells = visible.cells.take(range(*pos))
            assert visible.recover(pos[0], cells) == form
            if any(g.rgba != b"\xff" * (4 * g.width * g.height) for g in cells.cells):
                places.append(list(pos))
        at = visible.text.find(form, at + 1)
    return places


def ask(prepare, visible, row, old, counts):
    query = row["question"]
    if not norm(query) or norm(query) in old:
        counts["old_or_blank_question"] += 1
        return
    try:
        question = prepare(query)
    except UnavailableOutline:
        counts["unavailable_question"] += 1
        return
    if len(visible.cells) + len(question.cells) > 960:
        counts["too_long_question"] += 1
        return
    answers = prior.prior.forms(row, visible.text, True)
    if not answers or not all(norm(x) for x in answers):
        counts["empty_answer"] += 1
        return
    spans = {text: occurrences(visible, text) for text in answers}
    if not all(spans.values()):
        counts["split_or_overlength"] += 1
        return
    return dict(query=query, id=row["id"], ink=question.fingerprint, length=len(question.cells)), spans


def admit(prepare, p, oldtext, oldq, counts):
    text = p["context"]
    if len(p["qas"]) < 2:
        counts["few_questions"] += 1
        return
    if norm(text) in oldtext or len(retained(text)) < SIZE:
        counts["old_or_short"] += 1
        return
    try:
        page = prepare(text)
    except UnavailableOutline:
        counts["unavailable_source"] += 1
        return
    if len(page.cells) >= 960:
        counts["too_long"] += 1
        return
    candidates = [a for q in p["qas"] if (a := ask(prepare, page, q, oldq, counts))]
    for (left, la), (right, ra) in combinations(candidates, 2):
        if (
            left["id"] != right["id"]
            and norm(left["query"]) != norm(right["query"])
            and left["ink"] != right["ink"]
            and prior.prior.unique(la, ra)
        ):
            return (
                dict(context=text, ink=page.fingerprint, length=len(page.cells), queries=[left, right]),
                dict(offsets=list(page.offsets), answers=[la, ra]),
            )
    counts["no_distinct_pair"] += 1


def choose():
    engine = Shaper()
    raw, family, blocked, oldtext, oldq, baseline = denominators()
    total = {}
    all_options = []
    references = {}
    for lang in LANGUAGES:
        counters = Counter()
        winners = {}
        for document, d in enumerate(raw[lang]):
            title = norm(d["title"])
            root = family.root(title)
            if not title or root in blocked:
                counters["blocked_titles"] += 1
                continue
            for index, p in enumerate(d["paragraphs"]):
                counters["paragraphs"] += 1
                body = admit(engine, p, oldtext, oldq, counters)
                if not body:
                    continue
                counters["admitted"] += 1
                address = (lang, document, index)
                rank = signature([SALT, lang, root, address])
                if root in winners and winners[root][0]["rank"] < rank:
                    continue
                fields, key = body
                winners[root] = (
                    dict(
                        language=lang, rank=rank, group=signature(root), address=list(address), **fields
                    ),
                    key,
                )
        ordered = sorted(winners.values(), key=lambda pair: pair[0]["rank"])
        for hint, gold in ordered:
            all_options.append(hint)
            assert hint["rank"] not in references
            references[hint["rank"]] = gold
        total[lang] = dict(documents=len(raw[lang]), events=dict(counters), candidates=len(ordered))
        print(lang, total[lang], flush=True)
    assert len(all_options) == len(references) and len(all_options) > 0
    return all_options, references, dict(screen=baseline, languages=total)


def main(pin):
    start = perf_counter()
    root = cpu()
    bindings = bind(pin)
    if any(p.exists() for p in (CANDIDATES, OPTIONS, SOLUTIONS)):
        raise ValueError("Preserve earlier source addresses")
    options, answers, summary = choose()
    write(OPTIONS, options)
    write(SOLUTIONS, answers)
    report = dict(
        bindings=bindings,
        **summary,
        sources=sha(OPTIONS),
        references=sha(SOLUTIONS),
        cost=receipt(root, start),
    )
    assert report["cost"]["seconds"] < 5400 and not report["cost"]["swap_bytes"]
    write(CANDIDATES, report)
    print("Authenticated candidates", sha(CANDIDATES), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
