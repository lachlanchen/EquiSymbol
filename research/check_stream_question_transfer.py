"""Independent recount of the matched title and illustrated-answer comparison.

Read the exact five private prediction logs per case, rebuild text directly
from actions and picture digests, and recount the paired family intervals.
There are no model weights in this check.
"""

from __future__ import annotations
from collections import defaultdict, Counter
from contextlib import ExitStack
import base64
import gzip
import hashlib
import json
import re
import sys
import time
import unicodedata

import numpy as np
import regex

from research.stream_shelf import reader
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, NATIVE, NATIVE_HASH
from research.stream_question_transfer import HOME, PUB, TRUTH, PANEL

NAMES = ("spell", "varied", "boundary", "matched", "student")
PAIR = {"first", "last", "substitute", "competition", "subject_change"}
ALTERNATIVE = ("direct-zh", "direct-en", "drawing")
CROSS = {
    "both_origins": ("word-zh", "word-en"),
    "competition": ("first", "last"),
    "both_languages": ("direct-zh", "direct-en"),
    "subject_change": ("direct-zh/typed", "substitute"),
}
METADATA = {"glyph-origin": "glyph origin", "hanziyuan": "analysis", "make-me-a-hanzi": "hint"}


def simplify(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def cited(page, s):
    hits = set()
    line = simplify(s)
    for j, r in enumerate(page.sections, 1):
        key = METADATA.get(r["source"])
        if r["head"] != page.head or not key or key in r["abridged"] or not r["facts"].get(key):
            continue
        term = re.escape(simplify(r["facts"][key]))
        if re.search(rf"(?<!\w){term} \[{j}\]|\[{j}\] {term}(?!\w)", line):
            hits.add(key)
    return hits


def roman(s):
    return set(regex.findall(r"[\p{Latin}\p{M}]+", unicodedata.normalize("NFC", s).casefold()))


def decode(item, lex):
    v = item["answer"]
    q = v["reply"]
    assert [s["action"] for s in v["steps"]] == q["actions"]
    assert (16368 in q["actions"]) == (q["stop"] == "eos")
    if q["stop"] == "eos":
        assert q["actions"][-1] == 16368
    keys = list(dict.fromkeys(p["image"] for p in item["illustrations"]))
    images = []
    data = bytearray()
    for step in q["actions"]:
        if step == 16368:
            break
        if 0 <= step < 16368:
            data.extend(lex[step])
        else:
            assert 16384 <= step < 16384 + len(keys)
            images.append(keys[step - 16384])
            data.extend(b"\xef\xbf\xbc")
    assert [keys[k] for k in q["addresses"]] == images
    try:
        text = data.decode("utf-8")
    except UnicodeError:
        text = None
    assert text == v["raw"] and q["valid_utf8"] == (text is not None)
    return text or "", images, q["stop"] == "eos", q["valid_utf8"]


def fields(item, lex, gold, head, orig, entry):
    text, how, ended, valid = decode(item, lex)
    expected = gold["targets"]
    name = head in text
    tone = not roman(text).isdisjoint(roman(gold["mandarin"]))
    language = valid and ended and name and tone
    invalid = bool(re.search(r"\[\s*[Gg]\s*(?:[0-9]|[\]#…])", text))
    hits = [how[i : i + 1] == [v] for i, v in enumerate(expected)]
    pictures = how == expected and not invalid
    main = language and pictures
    has = cited(orig, text) if entry else set()
    return dict(
        first=hits[0],
        second=hits[1],
        reversed=how == expected[::-1],
        two=len(how) == 2,
        name=name,
        tone=tone,
        ended=ended,
        valid=valid,
        invalid_mark=invalid,
        pictures=pictures,
        language=language,
        main=main,
        cited=bool(has),
        grounded=main and bool(has),
        construction=main and bool(has - {"hint"}),
    )


def verify_cases(result, source, seal):
    truth = read(TRUTH)
    assert sha(NATIVE) == NATIVE_HASH
    lex = [base64.b64decode(s) for s in read(NATIVE)["bytes"]]
    scores = load_rows(HOME / "evaluated.jsonl.gz", result["scores"])
    sets = defaultdict(list)
    n = 0
    interventions = defaultdict(Counter)
    with ExitStack() as stack:
        shelves = {k: stack.enter_context(reader(k, pictures=False)) for k in ("fit", "test")}
        assert {k: a.identity for k, a in shelves.items()} == seal["settings"]["indices"]
        for i, (r, tag, word, mark) in enumerate(
            zip(scores, source["cases"], truth["words"], seal["files"], strict=True)
        ):
            method = tag["route"]
            assert hashlib.sha256(word.encode()).hexdigest() == tag["title"]
            files = HOME / "records" / f"{i:04d}.jsonl.gz"
            p = files.with_suffix(".seal")
            assert (
                sha(p) == mark and read(p)["binding"] == seal["digest"] and sha(files) == read(p)["rows"]
            )
            item = json.load(gzip.open(files))
            assert item["tag"] == r["tag"] == read(p)["tag"] and r["key"] == word
            assert all(item["tag"][k] == tag[k] for k in ("ordinal", "group", "route", "language"))
            db = shelves[tag["index"]]
            orig = db.lookup(word)
            new = {}
            for arm in NAMES:
                v = item["results"][arm]
                literal = v["literal"]
                retrieved = db.lookup(literal) if literal is not None else None
                assert v["found"] == (retrieved.head if retrieved else None)
                grade = dict(
                    title=literal == word,
                    returned=retrieved is not None,
                    entry=bool(orig and retrieved and orig.head == retrieved.head),
                )
                if method in ALTERNATIVE:
                    chosen = item["results"][v.get("reuse", arm)]
                    assert chosen["entry"] == v["entry"]
                    n += int("reuse" not in v)
                    gold = truth["art"][tag["ordinal"]]
                    assert (
                        gold["family"] == tag["group"]
                        and gold["targets"] == source["art"][tag["ordinal"]]["targets"]
                    )
                    grade.update(fields(chosen["reply"], lex, gold, word, orig, grade["entry"]))
                    c = interventions[method + "/" + arm]
                    c[
                        "no_entry"
                        if not grade["entry"]
                        else "pass"
                        if grade["main"]
                        else "both_wrong"
                        if not grade["pictures"] and not grade["language"]
                        else "pictures"
                        if not grade["pictures"]
                        else "name_reading_or_stop"
                    ] += 1
                    c["entry_has_order_error"] += int(
                        grade["entry"] and not grade["pictures"] and grade["reversed"]
                    )
                    c["no_entry_main"] += int(not grade["entry"] and grade["main"])
                assert grade == r["scores"][arm], (i, arm, grade, r["scores"][arm])
                new[arm] = grade
            sets[method].append((tag, new))
            if method.startswith("direct-"):
                sets[method + "/" + tag["cohort"]].append((tag, new))
    assert n == result["writer_calls"]
    return sets, interventions


def check(s, source):
    delta = 0.0
    intervals = 0
    for route, assess in s.items():
        a, b = CROSS.get(route, (route, route))
        x, y = source[a], source[b]
        assert len(x) == len(y) and all(i[0]["ordinal"] == j[0]["ordinal"] for i, j in zip(x, y))
        unit = 2 if route in PAIR else 1
        if unit == 2:
            assert all(meta["pair"] == i // 2 for i, (meta, _) in enumerate(y))
        m = len(x) // unit
        choice = np.random.default_rng(20270107).choice(m, (10000, m))
        for key, test in assess.items():
            assert test["units"] == m and test["n"] == len(x)
            all_hits = np.array(
                [[int(left[1][k][key] and r[1][k][key]) for k in NAMES] for left, r in zip(x, y)],
                dtype=np.int16,
            )
            assert test["hits"] == dict(zip(NAMES, all_hits.sum(axis=0)))
            signed = all_hits[:, [-1]] - all_hits[:, :-1]
            for j, k in enumerate(NAMES[:-1]):
                d = signed[:, j].astype(int)
                v = test["student_minus"][k]
                assert v["gains"] == int(d.clip(0).sum()) and v["losses"] == int((-d).clip(0).sum())
                estimates = d.reshape(m, unit).sum(1)[choice].sum(1) / len(x)
                vals = np.r_[np.percentile(estimates, [2.5, 97.5]), d.sum() / len(x)]
                delta = max(delta, float(abs(vals - [*v["interval"], v["delta"]]).max()))
                intervals += 1
    assert delta < 1e-14
    return intervals, delta


def main(pin):
    t = time.perf_counter()
    cg = cpu()
    path = PUB / "result.json"
    out = PUB / "recount.json"
    assert __debug__ and not out.exists() and sha(path) == pin
    x = read(path)
    assert sha(PANEL) == x["subjects"] and sha(PUB / "freeze.json") == x["freeze"]
    p = read(PANEL)
    assert sha(TRUTH) == p["truth"] and len(p["cases"]) == x["total"] == 1650
    sets, fails = verify_cases(x, p, read(PUB / "freeze.json"))
    m, error = check(x["stats"], sets)
    write(
        out,
        dict(
            result=pin,
            checker=sha(__file__),
            all_cases=x["total"],
            decisions=len(NAMES) * x["total"],
            complete_attempts=sum(len(sets[k]) for k in ALTERNATIVE) * len(NAMES),
            distinct_writes=x["writer_calls"],
            primary_exclusions=dict(fails),
            intervals=m,
            max_delta=error,
            checked=receipt(cg, t),
        ),
    )
    print(sha(out), m, error)


if __name__ == "__main__":
    main(*sys.argv[1:])
