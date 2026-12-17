"""Keep publisher-labelled answers and abstentions separate from model inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import sys
import tarfile
import time

from research import stream_held as held
from research.emit_stream_inline import cpu, receipt
from research.reading_confirmation import reserve as last
from research.reading_transfer import corpus, overlap
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.visual_reading import reserve as printing

PUBLIC = Path("evidence/stream-v1/visual-evidence")
PRIVATE = Path(".local/stream-v1/visual-evidence")
ROOT = PRIVATE / "source"
OUT = PUBLIC / "population.json"
RULE = "c03cb78f7bd4f292b335a45b63aefd19fc7e39ebbf325c22755745b6cb721ea4"
PRIOR = "1ac3ae22ad649dc1b48c40fc0f579afaaf1713558b45fdb106062a65ecb3d761"
RECENT = "0d355be4fb1de43132ba1b929b3d9ec0bc5ab9e5b74eb3f0d838669d6489c759"
FILES = {
    "train-v2.0.json": {
        "url": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
        "sha256": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    },
    "dev-v2.0.json": {
        "url": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
        "sha256": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    },
    "dureader_checklist.dataset.tar.gz": {
        "url": "https://bj.bcebos.com/paddlenlp/datasets/lic2021/dureader_checklist.dataset.tar.gz",
        "sha256": "d51553cfe1e025f8706e40417da065cbd097240ab2bf99077744489ada0e0ede",
    },
}
LIMIT = 960
SPAN = 96
LANG = ("en", "zh")
SPLIT = ("train", "calibration", "dev")
norm = held.norm


def digest(*items):
    return sha256(json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def files():
    if (
        not __debug__
        or sha(PUBLIC / "protocol.md") != RULE
        or sha(corpus.OUT) != PRIOR
        or sha(last.OUT) != RECENT
    ):
        raise ValueError("Check source, previous training and evaluation reservations")
    ledger = read(corpus.OUT)
    if sha(corpus.ROWS) != ledger["private"]["rows.jsonl.gz"] or sha(last.X) != read(last.OUT)["inputs"]:
        raise ValueError("Historical screen has changed")
    for name, meta in FILES.items():
        if sha(ROOT / name) != meta["sha256"]:
            raise ValueError("Verify publisher original " + name)
    return dict(
        study=RULE,
        prior=PRIOR,
        recent=RECENT,
        publishers=FILES,
        code={
            str(Path(p).resolve().relative_to(Path.cwd())): sha(p)
            for p in (
                __file__,
                overlap.__file__,
                overlap.SOURCE,
                held.__file__,
                printing.__file__,
                last.__file__,
                "research/answer_transfer/printer.py",
                "research/stream_exam_kit.py",
            )
        },
        fonts={k: list(v) for k, v in printing.FONTS.items()},
    )


def official(language, split):
    if language not in LANG or split not in ("train", "dev"):
        raise ValueError("No other split is used here")
    if language == "en":
        data = read(ROOT / f"{split}-v2.0.json")["data"]
    else:
        with tarfile.open(ROOT / "dureader_checklist.dataset.tar.gz", "r:gz") as z:
            item = z.getmember(f"dataset/{split}.json")
            if not item.isfile() or item.size > 80 << 20:
                raise ValueError("Invalid release member")
            data = json.load(z.extractfile(item))["data"]
    for a, d in enumerate(data):
        for b, p in enumerate(d["paragraphs"]):
            for c, q in enumerate(p["qas"]):
                title = d["title"] if language == "en" else p["title"]
                yield (a, b, c), title, p["context"], q


def intervals(passage, item):
    # Do not use a plausible token, empty marker or annotation attached to an
    # explicitly unanswerable item as positive evidence.
    impossible = item["is_impossible"]
    if not isinstance(impossible, bool):
        raise ValueError("Expect a publisher Boolean")
    if impossible:
        return [], "absent"
    spans = set()
    long = 0
    for x in item["answers"]:
        start = x["answer_start"]
        s = x["text"]
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or start < 0
            or not s.strip()
            or passage[start : start + len(s)] != s
        ):
            continue
        if len(s) > SPAN:
            long += 1
            continue
        spans.add((start, start + len(s)))
    return [list(s) for s in sorted(spans)], "present" if spans else "long" if long else "offset"


def group(language, title, paragraph):
    return digest("evidence-family-v1", language, norm(title) or norm(paragraph))


def partition(family):
    return "calibration" if int(family, 16) % 10 == 0 else "train"


def collection(split):
    for language in LANG:
        for address, title, p, q in official(language, split):
            yield language, address, group(language, title, p), p, q


def available(lang, address, family, p, q):
    question = q["question"]
    sites, label = intervals(p, q)
    if label in ("long", "offset"):
        return None, label
    if not norm(p) or not norm(question):
        return None, "empty"
    if len(p) + len(question) > LIMIT:
        return None, "width"
    return dict(
        id=digest("visual-evidence-v1", lang, q["id"], address, p, question),
        group=family,
        language=lang,
        question=question,
        passage=p,
        sites=sites,
        absent=(label == "absent"),
        publisher_id=str(q["id"]),
        address=list(address),
    ), label


def census(phase):
    return {k: Counter() for k in phase}


def development(screen):
    fonts = {k: printing.Print(k) for k in LANG}
    seen = census(LANG)
    output = []
    forbidden = {"question": set(), "passage": set(), "family": set()}

    @lru_cache(maxsize=None)
    def supported(k, p):
        return fonts[k].supports(p)

    for lang, at, family, p, item in collection("dev"):
        cnt = seen[lang]
        cnt["total"] += 1
        q = item["question"]
        a = norm(p)
        b = norm(q)
        forbidden["question"].add(b)
        forbidden["passage"].add(a)
        forbidden["family"].add(family)
        cnt["raw_absent" if item["is_impossible"] else "raw_present"] += 1
        row, label = available(lang, at, family, p, item)
        if row is None:
            cnt["omit_" + label] += 1
        elif screen.guard.overlaps(p) or screen.guard.overlaps(q):
            cnt["omit_guard"] += 1
        elif not supported(lang, p):
            cnt["omit_face"] += 1
        else:
            cnt[label] += 1
            output.append(row)
    return output, seen, forbidden


def guard_run(blocked):
    seen = overlap.Runs(sorted(blocked["passage"]))

    def check(g, p, q):
        if g in blocked["family"]:
            return "family"
        if q in blocked["question"]:
            return "question"
        if p in blocked["passage"] or seen.hit(p):
            return "passage"
        if q in blocked["passage"] or seen.hit(q):
            return "question_run"
        return None

    return check


def training(screen, blocked):
    # Screen the training fold before optical features or answer fitting.
    tensors = read(last.X)
    extra_p = {norm(x["passage"]) for x in tensors}
    extra_q = {norm(q) for x in tensors for q in x["questions"]}
    check = guard_run(
        dict(
            family=blocked["family"],
            question=blocked["question"] | extra_q,
            passage=blocked["passage"] | extra_p,
        )
    )
    counts = census(LANG)
    selected = []
    cal_sets = {"question": set(), "passage": set(), "family": set()}
    historical = lru_cache(maxsize=60000)(screen.check)
    # Save publisher order even when a passage has both positive and negative requests.
    for lang, at, family, p, item in collection("train"):
        c = counts[lang]
        c["total"] += 1
        c["raw_absent" if item["is_impossible"] else "raw_present"] += 1
        r, label = available(lang, at, family, p, item)
        if r is None:
            c["omit_" + label] += 1
            continue
        q = r["question"]
        query, paragraph = norm(q), norm(p)
        reason = check(family, paragraph, query)
        if reason:
            c["dev_" + reason] += 1
            continue
        reason = historical(p) or screen.check(q, True)
        if reason:
            c["prior_" + reason] += 1
            continue
        where = partition(family)
        if where == "calibration":
            cal_sets["question"].add(query)
            cal_sets["passage"].add(paragraph)
            cal_sets["family"].add(family)
        selected.append((where, r))
    check_cal = guard_run(cal_sets)
    trained = []
    cal = []
    for where, r in selected:
        c = counts[r["language"]]
        if where == "train":
            reason = check_cal(r["group"], norm(r["passage"]), norm(r["question"]))
            if reason:
                c["calibration_excluded_" + reason] += 1
                continue
        c[where + ("_absent" if r["absent"] else "_present")] += 1
        (trained if where == "train" else cal).append(r)
    return trained, cal, counts


def history(dev, cal, screen, slab_size=15000):
    """Check whole prior questions and passages, then exact 47-scalar windows."""
    recent = read(last.X)
    old_q = set(screen.q) | {norm(q) for r in recent for q in r["questions"]}
    old_passages = {norm(p) for _, p, _ in overlap.raw(overlap.collections())}
    for docs in [recent, printing.first.inputs(printing.PREVIOUS), printing.inputs(overlap.PRINTED)]:
        old_passages.update(norm(row["passage"]) for row in docs)
    older = overlap.Runs(sorted(old_passages))
    docs = dev + cal
    required = {norm(r["passage"]) for r in docs}
    q = {norm(r["question"]) for r in docs}
    hits = set()
    exact = set()
    questions = set()
    pending = set()

    def visit():
        if not pending:
            return
        index = overlap.Runs(sorted(pending))
        hits.update(p for p in required - hits if index.hit(p))
        pending.clear()

    n = 0
    for row in load_rows(corpus.ROWS, read(corpus.OUT)["private"]["rows.jsonl.gz"]):
        n += 1
        p, s = norm(row["passage"]), norm(row["question"])
        if s in q:
            questions.add(s)
        if p in required:
            exact.add(p)
        pending.add(p)
        if len(pending) >= slab_size:
            visit()
    visit()
    assert n == 335002 and all(p in hits for p in exact if len(p) >= 47)
    stats = {}
    for split, rows in (("dev", dev), ("calibration", cal)):
        counts = census(LANG)
        for r in rows:
            p, s = norm(r["passage"]), norm(r["question"])
            seen = dict(
                earlier_train_question=s in questions,
                earlier_train_passage=p in exact,
                earlier_train_run=p in hits,
                earlier_eval_question=s in old_q,
                earlier_eval_passage=p in old_passages,
                earlier_eval_run=bool(older.hit(p)),
            )
            r["overlap"] = seen
            c = counts[r["language"]]
            c["total"] += 1
            for key, v in seen.items():
                c[key] += int(v)
            c["any"] += int(any(seen.values()))
            c["any_train"] += int(any(v for k, v in seen.items() if k.startswith("earlier_train_")))
        stats[split] = counts
    return stats


def describe(rows):
    by = defaultdict(list)
    for r in rows:
        assert r["absent"] == (len(r["sites"]) == 0)
        by[r["language"]].append(r)
    return {
        k: dict(
            all=len(part),
            families=len(set(r["group"] for r in part)),
            distinct_questions=len(set(norm(r["question"]) for r in part)),
            pages=len(set(r["passage"] for r in part)),
            absent=sum(r["absent"] for r in part),
            present=sum(not r["absent"] for r in part),
            total_glyphs=sum(len(r["passage"]) + len(r["question"]) for r in part),
        )
        for k, part in by.items()
    }


def save(train, cal, dev):
    payload = {}
    keys = set()
    questions = set()
    families = set()
    for split, rows in zip(SPLIT, (train, cal, dev), strict=True):
        ids = {r["id"] for r in rows}
        q = {norm(r["question"]) for r in rows}
        g = {r["group"] for r in rows}
        assert not (families & g or keys & ids or questions & q) and len(ids) == len(rows)
        keys.update(ids)
        questions.update(q)
        families.update(g)
        for field in ("sources", "labels") if split == "dev" else ("rows",):
            path = PRIVATE / (split + "." + field + ".gz")
            records = rows
            if field == "sources":
                records = [
                    {k: r[k] for k in ("id", "group", "language", "question", "passage")} for r in rows
                ]
            if field == "labels":
                records = [
                    {k: r[k] for k in ("id", "sites", "absent", "overlap", "publisher_id", "address")}
                    for r in rows
                ]
            payload[path.name] = save_rows(path, records)
            assert len(records) == sum(
                x == y for x, y in zip(load_rows(path, payload[path.name]), records, strict=True)
            )
    return payload


def main(pin):
    start = time.perf_counter()
    root = cpu()
    if pin != RULE or OUT.exists():
        raise ValueError("Require unfilled reservation and study digest")
    binding = files()
    screen = overlap.Screen()
    dev, d, excluded = development(screen)
    print("dev", len(dev), time.perf_counter() - start, flush=True)
    train, cal, t = training(screen, excluded)
    print("training", len(train), len(cal), time.perf_counter() - start, flush=True)
    histories = history(dev, cal, screen)
    split = {k: describe(r) for k, r in zip(SPLIT, (train, cal, dev), strict=True)}
    gate = {
        k: all(
            split[s].get(k, {}).get(y, 0) >= n
            for s, n in (("train", 500), ("dev", 100))
            for y in ("absent", "present")
        )
        for k in LANG
    }
    private = save(train, cal, dev)
    cost = receipt(root, start)
    assert cost["seconds"] <= 3600 and not cost["swap_bytes"] and files() == binding
    write(
        OUT,
        dict(
            bindings=binding,
            screen=screen.binding,
            count=split,
            training=t,
            development=d,
            exposure=histories,
            private=private,
            qualified=gate,
            cost=cost,
        ),
    )
    print("terminal", gate, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
