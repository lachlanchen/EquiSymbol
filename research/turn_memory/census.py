"""Secure source projection, overlap exclusion and training-only action coverage."""

from collections import Counter, defaultdict
import re
import string
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from research.picture_conversation import data as d
from research.visual_reading import reserve as printing
from . import study as s
from .study import c

DEV = d.RAW / "dev-official.json"
TRAIN = d.RAW / "train-official.json"
SCORER = d.RAW / "official_eval.py"
PIN = "d42f70d686abc724a9169947a487f4509087ee69804277cc73950682cb700b4d"
FIT = "stories.jsonl.gz"
SOURCE = "requests.jsonl.gz"
MEDIA = "media.zip"
RUN = 80
MAXIMUM = 4096
ASK = 256
WIDTH = 96
PUNC = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
PIECES = re.compile(r"\S+")


def plain(x):
    return " ".join(x.casefold().split())


def ink(x):
    return "".join(" " if c.isspace() else c for c in x)


def norm(x):
    return " ".join(ARTICLES.sub(" ", x.lower().translate(PUNC)).split())


def dev():
    """Return only public source fields, never a key or a label from development."""
    for x in c.read(DEV, d.DEV)["data"]:
        yield {k: x[k] for k in ("id", "story", "source")} | dict(
            questions=[
                dict(turn=q["turn_id"], question=q["input_text"])
                for q in x["questions"]
            ]
        )


def formal(rows):
    seen = set()
    prior = {z["id"]: z for z in c.read(d.PUBLIC, s.PARTIAL)["cases"]}
    book = printing.Print("en")
    stats = Counter()
    ix = defaultdict(list)
    cases = []
    times = []
    with ZipFile(s.W / MEDIA, "x", allowZip64=True) as z:
        for j, r in enumerate(rows):
            ident = r["id"]
            story = r["story"]
            a = d.address(ident)
            assert ident not in seen
            seen.add(ident)
            domain = r["source"]
            ix[domain].append(j)
            turns = r["questions"]
            assert [q["turn"] for q in turns] == list(range(1, len(turns) + 1))
            stats["questions"] += len(turns)
            if a in prior:
                match = prior[a]
                assert (
                    match["text_sha256"] == c.digest(story)
                    and match["domain"] == domain
                )
                assert [c.digest(q["question"]) for q in turns[:4]] == [
                    v["text_sha256"] for v in match["questions"]
                ]
                stats["earlier"] += 1
            t = perf_counter()
            p = ink(story)
            capture = None
            printable = book.supports(p)
            if printable:
                page, sites = book.print(p)
                raw = printing.encode(page, "clean")
                capture = c.digest(raw)
                z.writestr(ZipInfo(str(j) + ".png"), raw)
                assert len(sites) == len(p)
                stats["raw_pixels"] += page.width * page.height
                stats["rasters"] += 1
            else:
                stats["unprintable"] += 1
                stats["unprintable_turns"] += len(turns)
            times.append(perf_counter() - t)
            if len(p) > MAXIMUM:
                stats["long"] += 1
                stats["long_turns"] += len(turns)
            stats["long_q"] += sum(len(x["question"]) > ASK for x in turns)
            stats["long_context"] += sum(
                len(x["question"]) + len(y["question"]) + 1 > ASK
                for x, y in zip(turns, turns[1:])
            )
            cases.append(
                dict(
                    id=ident,
                    index=j,
                    story=story,
                    domain=domain,
                    questions=turns,
                    prior=a in prior,
                    capture=capture,
                    story_sha256=c.digest(story),
                )
            )
    assert stats["earlier"] == 100 and set(ix) == set(d.DOMAINS)
    for ids in ix.values():
        assert len(ids) == 100
        for j, k in zip(ids, ids[1:] + ids[:1], strict=True):
            assert plain(cases[j]["story"]) != plain(cases[k]["story"])
            cases[j]["donor"] = k
    with ZipFile(s.W / MEDIA) as z:
        assert len(z.namelist()) == stats["rasters"]
        for case in cases:
            if case["capture"]:
                assert c.digest(z.read(str(case["index"]) + ".png")) == case["capture"]
    turn_map = [
        (
            r["index"],
            r["domain"],
            r["donor"],
            r["capture"],
            r["prior"],
            r["story_sha256"],
            [c.digest(q["question"]) for q in r["questions"]],
        )
        for r in cases
    ]
    import orjson

    result = dict(
        pages=len(cases),
        **stats,
        capture_s=sum(times),
        order_digest=c.digest(orjson.dumps(turn_map)),
    )
    return cases, result


def ngrams(text):
    for i in range(len(text) - RUN + 1):
        yield text[i : i + RUN]


def filter_stories(train, development):
    blocked = set(x["id"] for x in development)
    documents = set(plain(x["story"]) for x in development)
    chunks = set(v for text in documents for v in ngrams(text))
    questions = set(plain(q["question"]) for x in development for q in x["questions"])
    assert len(blocked) == len(development)
    stats = Counter(dev_unique_questions=len(questions))
    repeats = set()
    store = []
    known = set()
    for x in train:
        story = x["story"]
        a = plain(story)
        assert x["id"] not in known
        known.add(x["id"])
        stats["pool"] += 1
        stats["questions"] += len(x["questions"])
        if x["id"] in blocked:
            stats["same_id"] += 1
        elif a in documents:
            stats["same_story"] += 1
        elif any(ngram in chunks for ngram in ngrams(a)):
            stats["shared_substring"] += 1
        elif not a or len(story) > MAXIMUM:
            stats["blank_or_overlength"] += 1
        elif any(
            not q["input_text"].strip() or len(q["input_text"]) > ASK
            for q in x["questions"]
        ):
            stats["ineligible_question"] += 1
        else:
            stats["kept"] += 1
            stats["retained"] += len(x["questions"])
            for q in x["questions"]:
                v = plain(q["input_text"])
                if v in questions:
                    stats["repeated_fit_questions"] += 1
                    repeats.add(v)
            store.append(x)
    stats["distinct_repeats"] = len(repeats)
    stats["dev_turns_repeated"] = sum(
        plain(q["question"]) in repeats for x in development for q in x["questions"]
    )
    return store, stats


def inspect(train):
    stats = Counter()
    counts = Counter()
    for x in train:
        for a in x["answers"]:
            y = norm(a["input_text"])
            if y and len(a["input_text"].strip()) <= WIDTH:
                counts[y] += 1
    for x in train:
        p = ink(x["story"])
        seen = 0
        prior = ""
        for i, (q, a) in enumerate(zip(x["questions"], x["answers"], strict=True)):
            assert i + 1 == q["turn_id"] == a["turn_id"]
            aa = a["span_start"]
            bb = a["span_end"]
            if aa < 0:
                stats["no_rationale"] += 1
            elif not (0 <= aa < bb <= len(p) and ink(a["span_text"]) == p[aa:bb]):
                stats["broken_rationale"] += 1
            else:
                seen += 1
                stats["rationales"] += 1
            val = ink(a["input_text"]).strip()
            y = norm(val)
            if not y:
                stats["empty"] += 1
            if len(val) > WIDTH:
                stats["long_answer"] += 1
            direct = bool(val) and len(val) <= WIDTH and val.lower() in p.lower()
            stats["literal"] += int(direct)
            for n in (32, 64, 128, 256, 512, 1024, 2048):
                if counts[y] >= n and not direct:
                    stats["additional_" + str(n)] += 1
            if prior and len(prior) + 1 + len(q["input_text"]) > ASK:
                stats["long_context"] += 1
            prior = q["input_text"]
        if not seen:
            stats["no_rationale_page"] += 1
    thresholds = {
        str(n): sum(z >= n for z in counts.values())
        for n in (32, 64, 128, 256, 512, 1024, 2048)
    }
    return dict(
        annotations=stats,
        sizes=thresholds,
        histogram=[v for _, v in counts.most_common(16)],
    )


def main():
    t, b = s.begin(
        "census",
        s.R / "census.py",
        d.CODE,
        c.check(d.PUBLIC, s.PARTIAL),
        c.check(DEV, d.DEV),
        c.check(TRAIN, d.TRAIN),
        c.check(SCORER, PIN),
        "research/answer_transfer/printer.py",
        "research/visual_reading/reserve.py",
    )
    dev_rows, result = formal(list(dev()))
    print("Input projection", result, flush=True)
    train, counts = filter_stories(c.read(TRAIN, d.TRAIN)["data"], dev_rows)
    hist = inspect(train)
    files = {
        FIT: c.rows(s.W / FIT, train),
        SOURCE: c.rows(s.W / SOURCE, dev_rows),
        MEDIA: c.sha(s.W / MEDIA),
    }
    assert (
        counts["pool"] == 7199
        and counts["questions"] == 108647
        and len(dev_rows) == 500
    )
    print(counts, hist, flush=True)
    s.finish(
        "census",
        t,
        b,
        files=files,
        development=result,
        screen=counts,
        training=hist,
        window=RUN,
    )


if __name__ == "__main__":
    main()
