"""Use previously untrained DROP pages for a separate exchange check."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import re

import pyarrow.parquet as pq

from research import reserve_external_drawing as original
from research.reserve_external_drawing import (
    prev,
    prepared,
    Folio,
    sha,
    check,
    read,
    write,
    load_rows,
    save_rows,
    FILES,
    screen,
    norm,
    salt,
    pair,
    passages,
)

EARLIER = "1e072159cf1136d434ebb7275dd90064c7ac8a7d214b097e928b53e122923a32"
OFFSET = 4 * 129
CORPUS = Path(".local/stream-v1/corpus-training/drop-train-00000-of-00001.parquet")
VALID = prepared.raw("drop/validation.parquet")
PUBLIC = original.PUBLIC / "drop"
PRIVATE = original.PRIVATE / "drop"
STORE = PRIVATE / "input"
SIGNED = PUBLIC / "inputs.json"


def bind(plan):
    check(__debug__ and plan == sha(PUBLIC / "protocol.md"), "registered plan")
    base = original.checked(EARLIER)
    check(base["pictures"] == OFFSET, "separate drawings")
    check(
        sha(CORPUS) == "abb5e578c2156a61f83b56c066a922ec1c7c5140638a3f0f2a7c348fafe1cb35"
        and sha(VALID) == "7f9a3bdbb1b5909abfa25cbab693f89f47568c98e6e03473500d604f044c8f68",
        "publisher",
    )
    return dict(
        plan=plan,
        source=sha(CORPUS),
        valid=sha(VALID),
        parent=EARLIER,
        code=sha(__file__),
        adapter=sha(original.__file__),
    )


def family(x):
    # The two released prefixes are domain labels. Their numeric IDs
    # distinguish passages. No higher-level article key is supplied.
    if not re.fullmatch(r"(nfl|history)_[0-9]+", x):
        raise ValueError("unexpected identifier")
    return x


def extract(text, answers):
    if answers["types"] != ["span"] or len(answers["spans"]) != 1:
        return None
    span = answers["spans"][0].strip()
    i = text.find(span)
    if i < 0 or not 1 <= len(span) <= 96 or i != text.rfind(span):
        return None
    j = i + len(span)
    if i and text[i - 1].isalnum() and span[0].isalnum():
        return None
    if j < len(text) and text[j].isalnum() and span[-1].isalnum():
        return None
    return [{"text": span, "answer_start": i}]


def paragraphs():
    seen = {}
    for i, r in enumerate(pq.read_table(CORPUS).to_pylist()):
        name = family(r["section_id"])
        p = r["passage"]
        row = seen.setdefault(name, dict(lang="en", group=name, cluster=name, d=i, p=0, text=p, qas=[]))
        check(row["text"] == p, "one source per section")
        a = extract(p, r["answers_spans"])
        if a:
            row["qas"].append(dict(question=r["question"], id=r["query_id"], answers=a))
    return list(seen.values())


def select(face):
    pool = paragraphs()
    valid = pq.read_table(VALID, columns=["section_id", "passage", "question"]).to_pylist()
    groups = {family(r["section_id"]) for r in valid}
    blocks = {norm(r["question"]) for r in valid}
    archives = {}

    def walk():
        for key, rows in original.previous():
            total = 0
            for p in passages(rows):
                blocks.update(norm(q["question"]) for q in p["qas"])
                total += 1
                yield p["context"]
            archives[key] = total
        extra = {}
        for p in original.sources():
            blocks.update(norm(q["question"]) for q in p["qas"])
            extra[p["lang"]] = extra.get(p["lang"], 0) + 1
            yield p["text"]
        archives["external"] = extra
        extra = {r["section_id"]: r["passage"] for r in valid}
        archives["validation"] = len(extra)
        yield from extra.values()

    deny = screen([norm(p["text"]) for p in pool], walk())
    c = Counter()
    passed = []
    for i, doc in enumerate(pool):
        c["paragraphs"] += 1
        if i in deny or doc["group"] in groups:
            c["overlap"] += 1
            continue
        rec = pair(doc, blocks, face, c)
        if rec:
            passed.append({k: v for k, v in doc.items() if k != "qas"} | rec)
    chosen = []
    seen = set()
    cap = min(128, (1024 - OFFSET) // 4)
    for item in sorted(passed, key=lambda r: salt("english-drop", r["group"])):
        text = norm(item["text"])
        if text in seen:
            continue
        seen.add(text)
        chosen.append(item)
        c["nfl" if item["group"].startswith("nfl_") else "history"] += 1
        if len(chosen) == cap:
            break
    c["families"] = len(passed)
    c["enrolled"] = c["clusters"] = len(chosen)
    c["largest_cluster"] = int(bool(chosen))
    return {"en": chosen}, {"en": c}, archives


def make(folder):
    face = prepared.Second("eval")
    choices, stat, archives = select(face)
    print("source screen", stat, archives, flush=True)
    n = sum(len(x) for x in choices.values())
    check(n > 0, "no qualifying pages")
    camera = prev.Thumbnail(compiled=True)
    symbols, detail = prev.distinct(camera)
    symbols = symbols[OFFSET:]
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

    for lang in ("en",):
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
