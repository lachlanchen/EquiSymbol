"""Join the publisher's references only after full image and model closure."""

from collections import Counter, defaultdict
from itertools import combinations
from zipfile import ZipFile
import ast
import sys
import unicodedata

from research.visual_dialogue import common as c, responses
from . import corpus, fetch, project, seal, statistics as stats, study as s, write

LEDGER = s.W / "judgments.jsonl.gz"
DRAW_FILE = s.A / "vectors.json"
SCORE_RULE = s.A / "scoring.md"


def normal(text, fold=True):
    raw = unicodedata.normalize("NFKC", text)
    return " ".join((raw.casefold() if fold else raw).split())


def match(text, refs, status):
    if status != "complete" or not text or not normal(text):
        return dict(exact=False, sensitive=False, literal=False)
    return dict(
        exact=any(normal(text) == normal(x) for x in refs),
        sensitive=any(normal(text, False) == normal(x, False) for x in refs),
        literal=text in refs,
    )


def answers(value):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("Expected a string or list of alternatives")
    return [v for v in value if v.strip()]


def references(turns, data):
    """Recover the same page and event identities from the original releases."""
    if data["revision"] != fetch.REV or data["original"] != fetch.FILES:
        raise ValueError("Release changed")
    fetch.authenticate()
    result = {}
    pages = []
    for i, ((name, n), entry, blob, image) in enumerate(corpus.photos("test")):
        page = dict(
            lang=entry["lang"],
            source=corpus.identity(image),
            original=c.digest(blob),
            name=name,
            row=n,
            i=i,
            publisher=entry["id"],
        )
        qq = []
        for j, item in enumerate(corpus.leaves(entry["qa_pairs"])):
            turn = turns[len(result)]
            key = f"{i}/{j}"
            question = ast.literal_eval(item["question"])
            if (
                turn["key"] != key
                or c.digest(question) != turn["sha"]
                or any(turn[k] != v for k, v in page.items())
            ):
                raise ValueError("Source or question changed")
            qq.append(dict(key=key, q=question))
            result[key] = answers(ast.literal_eval(item["answer"]))
        pages.append(dict(page, questions=qq))
    assert (
        len(result) == len(turns) and len(pages) == data["population"]["test"]["pages"]
    )
    selection = corpus.evaluation(pages)
    for turn in turns:
        expected = selection.get(
            turn["key"], dict(first=None, paired=False, donor=None, rank=None)
        )
        assert all(turn[k] == value for k, value in expected.items())
        assert set(turn["variants"]) == (
            {"picture"} if turn["donor"] is None else set(s.MODES)
        )
    return result


def summarize(reply, status):
    return dict(
        text=reply.text,
        stop=reply.stop,
        status=status,
        visible=reply.displayed.ink.fingerprint,
        raw=reply.raw.fingerprint,
        steps=len(reply.feedback),
        fragment=any(seal.fragment(i) for i in reply.feedback),
        unidentified=bool(reply.displayed.unidentified),
    )


def recover(receipt, turns):
    """Consume only complete, authenticated, independently readable output blocks."""
    out = {q["key"]: {} for q in turns}
    for arm, mode in s.KEYS:
        name = write.key(arm, mode)
        report = receipt["conditions"][name]
        batches, errors = write.schedule(turns, mode)
        for i in errors:
            out[turns[i]["key"]][name] = dict(
                text=None,
                stop=None,
                status="input_error",
                visible=None,
                raw=None,
                steps=0,
                fragment=False,
                unidentified=False,
            )
        assert len(errors) == report["failures"]
        total = 0
        for part in report["blocks"]:
            first = part["first"]
            root = write.root(arm, mode, first)
            meta = seal.confirm(root, part["sha"])
            calls = (
                (r, number)
                for number, batch in enumerate(
                    batches[first : first + write.BEAT], first
                )
                for r in batch
            )
            raw = c.consume(root / write.RAW, meta["files"][write.RAW])
            with ZipFile(root / write.GALLERY) as archive:
                seen = set()
                for row, (r, number) in zip(raw, calls, strict=True):
                    assert all(
                        row[k] == v for k, v in write.address(turns, r, number).items()
                    )
                    response = responses.replay(archive, row, seen)
                    case = out[row["request"]]
                    assert name not in case
                    case[name] = summarize(response, row["display"]["status"])
                    total += 1
                assert len(seen) == len(archive.namelist()) == meta["packets"]
        assert total == report["calls"]
        print("recovered", name, total, flush=True)
    for q in turns:
        assert set(out[q["key"]]) == {
            write.key(a, m) for a, m in s.KEYS if m in q["variants"]
        }
    return out


def join(turns, replies, labels):
    pairs = defaultdict(list)
    for t in turns:
        if t["paired"]:
            pairs[t["lang"], t["source"]].append(t["key"])
    for t in turns:
        key = t["key"]
        refs = labels[key]
        other = []
        if t["paired"]:
            pair = pairs[t["lang"], t["source"]]
            assert len(set(pair)) == len(pair) == 2
            other = labels[next(x for x in pair if x != key)]
        items = {}
        for arm, entry in replies[key].items():
            status = entry["status"]
            text = entry["text"]
            grade = match(text, refs, status)
            items[arm] = dict(
                **grade,
                companion=match(text, other, status)["exact"],
                **{k: v for k, v in entry.items() if k != "text"},
            )
        yield dict(
            key=key,
            language=t["lang"],
            photo=t["source"],
            question=t["sha"],
            pair=t["paired"],
            first=t["first"],
            alternatives=len(refs),
            different=bool(refs and other and refs[0] != other[0]),
            control=t["donor"] is not None,
            answers=items,
        )


def detail(records):
    views = {}
    for arm, mode in s.KEYS:
        col = write.key(arm, mode)
        rows = [r for r in records if col in r["answers"]]
        report = {}
        for k in ("all", *s.LANG):
            choices = [r for r in rows if r["language"] == k or k == "all"]
            items = [r["answers"][col] for r in choices]
            flipped = Counter(
                (r["language"], r["photo"])
                for r in choices
                if r["pair"]
                and r["answers"][col]["companion"]
                and not r["answers"][col]["exact"]
            )
            report[k] = dict(
                n=len(items),
                **{
                    field: sum(v[field] for v in items)
                    for field in (
                        "exact",
                        "sensitive",
                        "literal",
                        "steps",
                        "unidentified",
                        "fragment",
                    )
                },
                status=Counter(v["status"] for v in items),
                stops=Counter(v["stop"] or "missing" for v in items),
                terminated=sum(v["stop"] in c.STOP for v in items),
                reciprocal_confusions=sum(n == 2 for n in flipped.values()),
            )
        views[col] = report
    changes = {}
    for left, right in combinations(dict.fromkeys((*stats.PRIMARY, *stats.CONTROL)), 2):
        by_language = {}
        for r in records:
            if {left, right} <= r["answers"].keys():
                a, b = (r["answers"][x] for x in (left, right))
                d = by_language.setdefault(r["language"], Counter())
                d["n"] += 1
                d["gain"] += int(b["exact"] and not a["exact"])
                d["loss"] += int(a["exact"] and not b["exact"])
                for k in ("visible", "stop", "raw"):
                    d[k] += int(a[k] != b[k])
        totals = Counter()
        for d in by_language.values():
            totals.update(d)
        changes[right + "-" + left] = dict(all=totals, language=by_language)
    return dict(
        views=views,
        changes=changes,
        alternative_counts=Counter(r["alternatives"] for r in records),
    )


def main(pin):
    started = s.begin("result")
    verified, receipt = seal.all_images(pin)
    if not verified["passed"]:
        raise ValueError("Run the physical audit first")
    data = s.read("data", verified["data"])
    bound = verified["bindings"] | s.bind(
        s.path("sealed"), s.R / "grade.py", s.R / "statistics.py", SCORE_RULE
    )
    requests = project.LISTS[1]
    turns = list(c.consume(s.FOLDER / requests, data["files"][requests]))
    assert len(turns) == data["evaluation"]["requests"]
    replies = recover(receipt, turns)
    labels = references(turns, data)
    ledger = list(join(turns, replies, labels))
    reports = detail(ledger)
    for name, report in reports["views"].items():
        assert report["all"]["status"] == Counter(
            verified["conditions"][name]["status"]
        )
    vectors = dict(stats.panels(ledger, s.LANG))
    results = {k: stats.calculate(v) for k, v in vectors.items()}
    decision = stats.decision(results)
    assert stats.SEED == s.SEED
    for path in (LEDGER, DRAW_FILE):
        if path.exists():
            raise FileExistsError(path)
    ledger_pin = c.rows(LEDGER, ledger)
    vector_pin = c.save(DRAW_FILE, vectors)
    print(decision, results["question"]["macro"]["values"], flush=True)
    s.publish(
        "result",
        started,
        bound,
        sealed=pin,
        data=verified["data"],
        outcomes=reports,
        ledger=ledger_pin,
        vectors=vector_pin,
        estimates=results,
        decision=decision,
        draws=stats.DRAWS,
        seed=s.SEED,
        control_seed=1 + s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
