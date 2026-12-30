"""Bind raw text to the visual course once, before either model is fit.

Only the training projection contains supervision. No development surface
or count enters a network input. The reference projection stays local.
"""

from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import orjson
from research.visual_reading import reserve as print_source
from . import study as s
from .study import c

PROJECT = Path("../ImagizedLanguageModel")
PREVIOUS = PROJECT / "references/evidence/multiple_ink_runs_v1"
BASE = PROJECT / "data/raw"
ARCHIVES = {
    BASE
    / "multispanqa/release.zip": "f192915e34e4d9b03bd917e9e20ff4dd204da8f1fdbdb175432485c7028905bb",
    s.W
    / "expanded.zip": "3d122069b31e0505efe1f42ad3df16ba44c37231ecab055d104f6d5f47554499",
    BASE
    / "dureader2/dureader_raw.zip": "643aa0d555b684bf3da68dc92516711223cecc899ed53f9e1ef1113dd44af571",
}
CORPUS = "fbfb35f8b24cf402363692299d1b4b0d6b76d55778550f6cc0478ea5016b592e"
CONFIRM = "d8c16a3caa8d8eb97bd5bac4c175093a20515b801c09b42840539abdd1b57852"
TRAIN = "train.jsonl.gz"
QUESTIONS = "requests.jsonl.gz"
REF = "answers.jsonl.gz"
MAX = 1200
ITEM = 96
ASK = 160


def fold(x):
    return "".join(x.casefold().split())


def norm(x):
    return fold(x).strip(".,!。！？")


def clean(x):
    return " ".join(x.split())


def runs(terms, tags):
    offsets = []
    at = 0
    for word, label in zip(terms, tags, strict=True):
        if label == "B":
            offsets.append([at, at + len(word)])
        elif label == "I":
            if not offsets or offsets[-1][1] + 1 != at:
                raise ValueError("Noncontiguous continuation")
            offsets[-1][1] = at + len(word)
        elif label != "O":
            raise ValueError("Unknown label")
        at += len(word) + 1
    p = " ".join(terms)
    return p, [p[i:j] for i, j in offsets]


def english(train):
    name = "train" if train else "valid"
    store = {}
    for short, (path, folder) in enumerate(
        zip(
            list(ARCHIVES)[:2],
            ["MultiSpanQA_data", "MultiSpanQA_expand_data"],
            strict=True,
        )
    ):
        with ZipFile(path) as z:
            records = orjson.loads(z.read(f"{folder}/{name}.json"))["data"]
        for r in records:
            p, targets = runs(r["context"], r["label"])
            assert int(r["num_span"]) == len(targets)
            q = " ".join(r["question"])
            ident = str(r["id"])
            a = dict(
                raw_id=ident,
                language="en",
                full=len(p),
                asked=len(q),
                question=q[:ASK],
                passage=p[:MAX],
                refs=[targets],
            )
            if ident in store:
                b = store[ident]
                if short != 1 or b["expanded"] or any(b[k] != v for k, v in a.items()):
                    raise ValueError("English annotation mismatch " + c.digest(ident))
                b["expanded"] = True
            else:
                store[ident] = dict(
                    **a,
                    collection="basic" if not short else "extension",
                    expanded=bool(short),
                )
    yield from store.values()


def chinese(train):
    side = "train" if train else "dev"
    with ZipFile(list(ARCHIVES)[2]) as z:
        for part in ("search", "zhidao"):
            with z.open(f"raw/{side}set/{part}.{side}.json") as f:
                for line in f:
                    r = orjson.loads(line)
                    if r["question_type"] != "ENTITY":
                        continue
                    refs = []
                    for items in r.get("entity_answers", []):
                        row = list(dict.fromkeys(a for x in items if (a := clean(x))))
                        if row and row not in refs:
                            refs.append(row)
                    if not refs:
                        continue
                    docs = [
                        clean(" ".join(doc["paragraphs"])) for doc in r["documents"][:4]
                    ]
                    p = " ".join(x[:300] for x in docs)[:MAX]
                    if p.strip():
                        q = clean(r["question"])
                        yield dict(
                            raw_id=str(r["question_id"]),
                            language="zh",
                            full=len(" ".join(docs)),
                            asked=len(q),
                            question=q[:ASK],
                            passage=p,
                            refs=refs,
                            collection=part,
                            expanded=False,
                        )


def occurrences(p, t):
    if not t or len(t) > ITEM:
        return []
    begin = 0
    answer = []
    while (i := p.find(t, begin)) >= 0:
        answer.append([i, i + len(t)])
        begin = i + 1
    return answer


def cases(training):
    from itertools import chain

    for i, v in enumerate(chain(english(training), chinese(training))):
        ident = s.key("train" if training else "dev", v["language"], v["raw_id"], i)
        yield dict(**v, id=ident)


def previous():
    old = c.read(PREVIOUS / "corpus.json", CORPUS)["held"]
    new = c.read(PREVIOUS / "confirmation-split.json", CONFIRM)["ids"]
    result = {str(x): "first" for x in old}
    for x in new:
        assert str(x) not in result
        result[str(x)] = "confirmation"
    assert len(result) == 544
    return result


def donors(xs):
    buckets = defaultdict(list)
    for r in xs:
        buckets[r["collection"]].append(r)
    for group in buckets.values():
        for k in ("question", "passage"):
            seq = sorted(group, key=lambda x: (len(x[k]), x["id"]))
            for i, x in enumerate(seq):
                d = next(
                    seq[(i + j) % len(seq)]
                    for j in range(1, len(seq))
                    if fold(x[k]) != fold(seq[(i + j) % len(seq)][k])
                )
                x[k + "_donor"] = d["id"]


def flags(row, face):
    return {k: face.supports(row[k]) for k in ("question", "passage")}


def token(row, k):
    return c.digest(fold(row[k]))


def main():
    t, b = s.begin(
        "roster",
        s.R / "sources.py",
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
        PREVIOUS / "corpus.json",
        PREVIOUS / "confirmation-split.json",
    )
    for f, pin in ARCHIVES.items():
        c.check(f, pin)
    fonts = {k: print_source.Print(k) for k in ("en", "zh")}
    b.update(c.pins([x.path for x in fonts.values()]))
    old = previous()
    requests = []
    references = []
    totals = defaultdict(Counter)
    names = set()
    counts = Counter()
    for x in cases(False):
        stats = totals[x["collection"]]
        stats["n"] += 1
        stats["expanded"] += x["expanded"]
        stats["clipped"] += len(x["passage"]) < x["full"]
        stats["shortened_questions"] += len(x["question"]) < x["asked"]
        raw = x.pop("raw_id")
        prev = old.get(raw)
        if prev:
            counts[prev + "_" + x["language"]] += 1
            names.add(raw)
        refs = x.pop("refs")
        refs0 = list(dict.fromkeys(refs[0]))
        printable = flags(x, fonts[x["language"]])
        stats["printable"] += all(printable.values())
        q = dict(**x, prior=prev, printable=printable, group=token(x, "passage"))
        requests.append(q)
        complete = all(occurrences(x["passage"], y) for y in refs0)
        stats["first_complete"] += complete
        stats["empty"] += not refs0
        stats["multiple"] += all(len(set(map(norm, a))) > 1 for a in refs)
        references.append(dict(id=x["id"], raw_id=raw, refs=refs))
    print("development", len(requests), dict(counts), "known", len(names), flush=True)
    assert names == set(old) and sum(counts.values()) == 544
    donors(requests)
    pages = {x["group"] for x in requests}
    prompts = {token(x, "question") for x in requests}
    outputs = defaultdict(Counter)
    used = set()

    def fit():
        for v in cases(True):
            name = v["collection"]
            stat = outputs[name]
            stat["n"] += 1
            if stat["n"] % 10000 == 0:
                print("source", name, stat["n"], flush=True)
            p = token(v, "passage")
            q = token(v, "question")
            signature = (v["question"], v["passage"])
            if p in pages:
                stat["same_passage"] += 1
                continue
            if q in prompts:
                stat["same_question"] += 1
                continue
            if signature in used:
                stat["duplicate"] += 1
                continue
            first = list(dict.fromkeys(v["refs"][0]))
            addr = [occurrences(v["passage"], a) for a in first]
            if not all(addr):
                stat["unavailable"] += 1
                continue
            if not all(flags(v, fonts[v["language"]]).values()):
                stat["unsupported"] += 1
                continue
            used.add(signature)
            stat["kept"] += 1
            stat["empty"] += not first
            stat["multi"] += len(first) > 1
            stat["repeated"] += any(len(g) > 1 for g in addr)
            stat["items"] += len(first)
            stat["sites"] += sum(map(len, addr))
            stat["marks"] += len(v["passage"]) + len(v["question"])
            yield dict(
                id=v["id"],
                language=v["language"],
                collection=name,
                question=v["question"],
                passage=v["passage"],
                groups=addr,
                sites=[a for sites in addr for a in sites],
                absent=not first,
            )

    files = {}
    for k, data in [(TRAIN, fit()), (REF, references), (QUESTIONS, requests)]:
        files[k] = c.rows(s.W / k, data)
    assert sum(x["kept"] for x in outputs.values()) == len(used)
    assert len({x["id"] for x in requests}) == len(requests)
    marks = [
        (
            x["id"],
            x["group"],
            c.digest(x["question"]),
            x["question_donor"],
            x["passage_donor"],
        )
        for x in requests
    ]
    pins = {str(k): v for k, v in ARCHIVES.items()}
    c.verify(pins)
    s.finish(
        "roster",
        t,
        b,
        verified=True,
        files=files,
        archives=pins,
        questions=len(requests),
        groups=len(pages),
        fit=len(used),
        prior=dict(counts),
        training={k: dict(v) for k, v in outputs.items()},
        evaluation={k: dict(v) for k, v in totals.items()},
        ordered=c.digest(orjson.dumps(marks)),
    )


if __name__ == "__main__":
    main()
