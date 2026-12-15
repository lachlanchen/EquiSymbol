"""Select new development articles before reading any exchange scores."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys
import json
import re

from radial.stream_folio import Folio
from research import reserve_stream_rotation as prev, enroll_stream_parallel as prepared
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from research.ilm_biography_data import check

held = prepared.held
norm = held.norm
PUBLIC = prev.PUBLIC / "external"
PRIVATE = prev.PRIVATE / "external"
STORE = PRIVATE / "input"
SIGNED = PUBLIC / "inputs.json"
ORIGINAL = Path(".local/native-glyph-v1/grounded-reading")
ZIP = Path(".local/stream-v1/corpus-training/quoref-train-dev-v0.1.zip")
ENGLISH = Path(".local/squad/train-v1.1.json")
COURT = ORIGINAL / "cjrc-dev.json"
PANEL = ORIGINAL / "panel.json"
SOURCES = {
    ZIP: "aacde0863c04ba6e9ab46995ea844a5b0c6cea58a77ab6fd86a128e33a3ad8fb",
    COURT: "5b93979df9085fcf1b3f72481aa19e6625c4b2da175925d4c9a90f6494c4ef8b",
    ORIGINAL / "cjrc-train.json": "da5d236c94c9150c03aba54da02548f6f458eaeb39b8ea29e7897351d2a7b56e",
    PANEL: "90a4e1a258997387100c2f597311795f7c1d42154f9573335014ecdfb68df3ed",
    ENGLISH: "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    held.RAW / "xquad.en.json": "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29",
    held.RAW / "xquad.zh.json": "691d0b3359bc6b8faa8de931dfdfe21d50a65861ae348e32a0d1a0190b0c8835",
    held.MLQA: "246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8",
    **{prepared.raw(k): v for k, v in prepared.PINS.items() if "train" in k},
}
FILES = ("palette.zip", "questions.gz", "answers.gz", "addresses.gz")
PINS = Path(__file__).resolve()
CODE = [PINS, prev.__file__, prepared.__file__, prepared.paint.__file__, held.__file__]


def bind(plan):
    check(__debug__ and plan == sha(PUBLIC / "protocol.md"), "protocol")
    check(all(sha(k) == v for k, v in SOURCES.items()), "original sources")
    check(sum("train" in k for k in prepared.PINS) == 2, "supervision")
    return dict(
        plan=plan,
        sources={p.name: v for p, v in SOURCES.items()},
        method={Path(p).name: sha(p) for p in CODE},
        face=prepared.EXTRA["eval"][-1],
        rotation=prev.bind(),
    )


def salt(*xs):
    return sha256(
        json.dumps(["external-606329", *xs], ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def english(train=False):
    with ZipFile(ZIP) as source:
        part = "train" if train else "dev"
        return json.loads(source.read("quoref-train-dev-v0.1/quoref-" + part + "-v0.1.json"))["data"]


def passages(rows):
    for article in rows:
        for p in article["paragraphs"]:
            yield p


def previous():
    yield "quoref", english(True)
    for name, path in (
        ("cjrc", ORIGINAL / "cjrc-train.json"),
        ("squad", ENGLISH),
        ("cmrc", prepared.raw("cmrc2018/cmrc2018_train.json")),
        ("drcd", prepared.raw("drcd/DRCD_training.json")),
    ):
        yield name, read(path)["data"]
    for lang in ("en", "zh"):
        yield "xquad-" + lang, read(held.RAW / ("xquad." + lang + ".json"))["data"]
        yield "mlqa-" + lang, held.exam("mlqa-" + lang)
    yield (
        "prior",
        [dict(paragraphs=[dict(context=p["passage"], qas=p["questions"]) for p in read(PANEL)])],
    )


def screen(texts, docs):
    """A shared 64-run contains a complete 32-cell block on this source's grid."""
    sys.path.insert(0, str(held.WORK / "deps"))
    import ahocorasick

    entries = defaultdict(list)
    for i, x in enumerate(texts):
        if len(x) >= 64:
            for j in range(0, len(x) - 31, 32):
                entries[x[j : j + 32]].append((i, j))
        elif x:
            entries[x].append((i, 0))
    engine = ahocorasick.Automaton()
    for pattern, sites in entries.items():
        engine.add_word(pattern, (len(pattern), sites))
    engine.make_automaton()
    omitted = set()
    for passage in docs:
        old = norm(passage)
        for end, (width, loc) in engine.iter(old):
            start = end + 1 - width
            for i, j in loc:
                if i in omitted:
                    continue
                target = texts[i]
                if len(target) < 64:
                    omitted.add(i)
                    continue
                left = 0
                while left < min(32, start, j) and target[j - 1 - left] == old[start - 1 - left]:
                    left += 1
                need = 32 - left
                if (
                    len(old) >= end + 1 + need
                    and len(target) >= j + 32 + need
                    and target[j + 32 : j + 32 + need] == old[end + 1 : end + 1 + need]
                ):
                    omitted.add(i)
    return omitted


def filter_history(pages):
    blocked = set()
    sources = {}
    training = defaultdict(set)

    def walk():
        for name, docs in previous():
            total = 0
            if name == "quoref":
                training["en"].update(norm(d["title"]) for d in docs)
            if name == "cjrc":
                training["zh"].update(str(d["caseid"]) for d in docs)
            for p in passages(docs):
                for q in p["qas"]:
                    blocked.add(norm(q["question"]))
                total += 1
                yield p["context"]
            sources[name] = total

    hits = screen([norm(p["text"]) for p in pages], walk())
    return hits, blocked, sources, training


def sources():
    for lang, book in (("en", english()), ("zh", read(COURT)["data"])):
        for i, doc in enumerate(book):
            for j, p in enumerate(doc["paragraphs"]):
                group = norm(doc["title"]) if lang == "en" else str(doc["caseid"])
                heading = group if lang == "en" else norm(p["casename"])
                yield dict(
                    lang=lang,
                    group=group,
                    cluster=heading or "other",
                    d=i,
                    p=j,
                    text=p["context"],
                    qas=p["qas"],
                )


def site(p, q):
    if str(q.get("is_impossible", False)).lower() != "false":
        return None
    spans = Counter()
    for a in q["answers"]:
        t = a["text"]
        start = a["answer_start"]
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not (0 <= start and p[start : start + len(t)] == t)
        ):
            continue
        begin = start + len(t) - len(t.lstrip())
        end = start + len(t.rstrip())
        if 1 <= end - begin <= 96:
            spans[begin, end] += 1
    if not spans:
        return None
    ordered = spans.most_common()
    (a, b), n = ordered[0]
    if n * 2 < len(q["answers"]) or (len(ordered) > 1 and ordered[1][1] == n):
        return None
    if p.find(p[a:b]) != a or p.rfind(p[a:b]) != a:
        return None
    return a, b


def pair(page, blocks, face, counts):
    p = page["text"]
    if not p or len(p) >= 960:
        return None
    questions = []
    for q in page["qas"]:
        text = q["question"]
        if not norm(text) or norm(text) in blocks or len(p) + len(text) > 960:
            continue
        position = site(p, q)
        if position is not None and all(face.cell(c) is not None for c in text):
            questions.append((str(q["id"]), text, position))
    if len(questions) < 2:
        return None
    counts["two_candidates"] += 1
    if any(face.cell(c) is None for c in p):
        return None
    candidate = []
    for left, right in combinations(questions, 2):
        if not prev.spaced(left[2], right[2]) or norm(left[1]) == norm(right[1]):
            continue
        qs = [left[1], right[1]]
        sites = [left[2], right[2]]
        if any(not prev.possible(p[a:b], qs) for a, b in sites):
            continue
        rank = salt("pair", page["lang"], page["group"], page["p"], left[0], right[0])
        pattern = r"[A-Za-z]+" if page["lang"] == "en" else r"[\u3400-\u4dbf\u4e00-\u9fff]"
        matches = [x.span() for x in re.finditer(pattern, p) if prev.possible(x.group(), qs)]
        for x in sorted(matches, key=lambda x: salt("decoy", rank, x)):
            if all(prev.spaced(x, y) for y in sites):
                sites.append(x)
            if len(sites) == 4:
                break
        if len(sites) == 4:
            candidate.append(dict(rank=rank, qs=qs, ids=[left[0], right[0]], sites=sites))
    counts["pairs"] += len(candidate)
    return min(candidate, key=lambda a: a["rank"]) if candidate else None


def select(face):
    articles = list(sources())
    hits, blocks, collections, training = filter_history(articles)
    stat = {k: Counter() for k in prev.LANG}
    ranked = defaultdict(list)
    for index, item in enumerate(articles):
        lang = item["lang"]
        count = stat[lang]
        count["paragraphs"] += 1
        if index in hits:
            count["overlap"] += 1
            continue
        if not item["group"] or item["group"] in training[lang]:
            count["training_family"] += 1
            continue
        cand = pair(item, blocks, face, count)
        if cand is None:
            continue
        kept = {k: v for k, v in item.items() if k != "qas"}
        ranked[lang, item["group"]].append(kept | cand)
    selected = {}
    used = set()
    for lang in prev.LANG:
        bands = sorted((k for k in ranked if k[0] == lang), key=lambda k: salt("article", *k))
        stat[lang]["families"] = len(bands)
        chosen = []
        for k in bands:
            rec = min(ranked[k], key=lambda x: x["rank"])
            normalized = norm(rec["text"])
            if normalized in used:
                continue
            used.add(normalized)
            chosen.append(rec)
            if len(chosen) == 128:
                break
        selected[lang] = chosen
        stat[lang]["enrolled"] = len(chosen)
        distribution = Counter(r["cluster"] for r in chosen)
        stat[lang]["clusters"] = len(distribution)
        stat[lang]["largest_cluster"] = max(distribution.values(), default=0)
    return selected, stat, collections


def make(folder):
    face = prepared.Second("eval")
    choices, stat, archives = select(face)
    print("source screen", stat, archives, flush=True)
    n = sum(len(x) for x in choices.values())
    check(n > 0, "no qualifying pages")
    camera = prev.Thumbnail(compiled=True)
    symbols, detail = prev.distinct(camera)
    check(len(symbols) >= 4 * n, "distinct symbols")
    palette = prev.run.extra.Palette()
    inputs = []
    labels = []
    lineage = []
    printed = set()
    hidden = set()
    (blank,) = palette.add(Folio((prev.run.transfer.study.BLANK.anonymous(),)))

    def spell(text):
        glyphs = Folio(tuple(face.cell(c).anonymous() for c in text))
        keys = palette.add(glyphs)
        printed.update(keys)
        return keys

    def add(group, lang, source, q, slot, mode, turn, position, erase=False):
        key = len(inputs)
        check(len(source) + len(q) <= 960, "intact passage")
        inputs.append(dict(index=key, q=q if not erase else [blank] * len(q), p=source))
        begin, end = position
        labels.append(
            dict(
                index=key,
                group=group,
                lang=lang,
                slot=slot,
                mode=mode,
                turn=turn,
                blank=erase,
                start=begin,
                end=end,
                target=source[begin:end],
            )
        )

    for lang in prev.LANG:
        for example in choices[lang]:
            group = len(lineage)
            original = spell(example["text"])
            prompts = [spell(q) for q in example["qs"]]
            sites = example["sites"]
            tiles = palette.add(Folio(tuple(symbols[group * 4 : group * 4 + 4])))
            hidden.update(tiles)
            lineage.append(dict(**example, original=original, tiles=tiles, prompts=prompts))
            for slot, q in enumerate(prompts):
                add(group, lang, original, q, slot, "original", 0, sites[slot])
            for turn in range(4):
                frame, boundaries = prev.revised(original, sites, "four", turn, tiles + tiles)
                check(len({frame[a] for a, b in boundaries if a + 1 == b}) == 4, "all roles")
                for slot, q in enumerate(prompts):
                    for erased in (False, True):
                        add(group, lang, frame, q, slot, "four", turn, boundaries[slot], erased)
    check(len(hidden) == 4 * n and len(inputs) == len(labels) == 18 * n, "all views")
    keys = list(map(bytes, camera(palette.cells)))
    check(
        {keys[i] for i in printed}.isdisjoint(keys[i] for i in hidden)
        and len(set(keys[i] for i in hidden)) == 4 * n,
        "thumbnail isolation",
    )
    palette.export(folder / "palette.zip")
    with ZipFile(folder / "palette.zip") as z:
        check(prev.run.extra.restore(z) == palette.cells, "palette")
    for f, rows in (("questions.gz", inputs), ("answers.gz", labels), ("addresses.gz", lineage)):
        save_rows(folder / f, rows)
    return dict(
        archives=archives,
        counts=stat,
        requests=len(inputs),
        n=n,
        pictures=4 * n,
        prior_signs=detail,
        qualifies={k: v["enrolled"] >= 24 for k, v in stat.items()},
        files={f: sha(folder / f) for f in FILES},
    )


def main(plan):
    start = perf_counter()
    owner = prev.cpu()
    check(not (SIGNED.exists() or STORE.exists()), "keep original rotation")
    bound = bind(plan)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        base = Path(tmp)
        result = make(base)
        check(bind(plan) == bound, "inputs unchanged")
        cost = prev.receipt(owner, start)
        check(cost["seconds"] <= 5400 and not cost["swap_bytes"], "limits")
        base.rename(STORE)
        write(SIGNED, dict(bindings=bound, **result, cost=cost))
    print(sha(SIGNED), result["counts"], cost)


def checked(pin):
    check(sha(SIGNED) == pin, "external registration")
    r = read(SIGNED)
    check(r["bindings"] == bind(r["bindings"]["plan"]), "input sources")
    check(
        set(r["files"]) == set(FILES) and all(sha(STORE / f) == p for f, p in r["files"].items()),
        "roster and pictures",
    )
    return r


def palette(r):
    with ZipFile(STORE / "palette.zip") as z:
        return prev.run.extra.restore(z)


def inputs(pin):
    r = checked(pin)
    bank = palette(r)
    n = 0
    for question in load_rows(STORE / "questions.gz", r["files"]["questions.gz"]):
        check(n == question["index"], "order")
        q, p = (prev.page(question[k], bank) for k in ("q", "p"))
        yield dict(index=n, sizes=[len(q), len(p)], q_pixels=q.fingerprint, p_pixels=p.fingerprint), q, p
        n += 1
    check(n == r["requests"], "complete")


if __name__ == "__main__":
    main(*sys.argv[1:])
