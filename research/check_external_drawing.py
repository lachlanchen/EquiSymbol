"""Verify the anonymous readout, then rebuild held assignments from original offsets."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import sys

from research import emit_external_drawing as emission, audit_stream_rotation as independent
from research import reserve_external_drawing as one
from research.ilm_biography_data import check, read, write, sha
from research.stream_exam_kit import load_rows

prev = one.prev


def records(data, info, name):
    return load_rows(data.STORE / name, info["files"][name])


def check_ink(key, pin):
    data, report, folder, answers = emission.sealed(key, pin)
    steps = Counter()
    recovered = set()
    largest = 0.0
    tiles = ties = questions = 0
    with ExitStack() as stack:
        store = stack.enter_context(ZipFile(folder / "answers.zip"))
        files = {k: stack.enter_context((folder / (k + ".logits")).open("rb")) for k in emission.ARMS}
        for row, (spec, q, p) in zip(answers, data.inputs(report["bindings"]["inputs"]), strict=True):
            check(q == q.strip_labels() and p == p.strip_labels(), "anonymous")
            check(row == spec | dict(arms=row["arms"], scores=row["scores"]), "source")
            check(set(emission.ARMS) == set(row["arms"]) == set(row["scores"]), "all conditions")
            for name, item in row["arms"].items():
                check(name == item["arm"], "method")
                n, equal, err = prev.grade.check(store, p, item, files, row)
                largest = max(largest, err)
                steps["legal"] += n
                steps[name] += 1
                tiles += item["length"]
                ties += int(equal > 1)
                recovered.add(item["rgba"])
            questions += 1
        check(all(not f.read(1) for f in files.values()), "all arrays")
        check(
            len(store.namelist()) == len(recovered) == report["unique"]
            and recovered == set(store.namelist()),
            "all ink",
        )
    check(steps == report["counts"] and questions == report["requests"], "release")
    return dict(
        requests=questions,
        outputs=questions * len(emission.ARMS),
        counts=steps,
        cells=tiles,
        ties=ties,
        max_error=largest,
    ), report["bindings"]["inputs"]


def origin(key):
    if key == "external":
        return {(r["lang"], r["d"], r["p"]): r for r in one.sources()}
    return {(r["lang"], r["d"], r["p"]): r for r in emission.SESSIONS[key].paragraphs()}


def check_groups(key, inputs):
    data = emission.SESSIONS[key]
    info = data.checked(inputs)
    bank = data.palette(info)
    labels = records(data, info, "answers.gz")
    questions = records(data, info, "questions.gz")
    books = origin(key)
    face = one.prepared.Second("eval")
    h = prev.originals()
    symbols = {g.digest for g in h}
    hidden = set()
    terms = set()
    if key == "drop":
        prior = one.checked(data.EARLIER)
        first = one.palette(prior)
        terms = {
            first[k].digest for trial in records(one, prior, "addresses.gz") for k in trial["tiles"]
        }
    exposed = set()
    families = set()
    texts = set()
    n = 0

    def check_source(text, codes):
        exposed.update(codes)
        check(
            len(codes) == len(text)
            and all(face.cell(c).anonymous() == bank[k] for k, c in zip(codes, text, strict=True)),
            "authentic source print",
        )

    for i, page in enumerate(records(data, info, "addresses.gz")):
        item = books[page["lang"], page["d"], page["p"]]
        fam = item["lang"], item["group"]
        passage = page["text"]
        check(
            item["text"] == passage
            and item["cluster"] == page["cluster"]
            and item["group"] == page["group"],
            "publisher passage",
        )
        check(fam not in families and one.norm(passage) not in texts, "distinct families")
        texts.add(one.norm(passage))
        families.add(fam)
        check_source(passage, page["original"])
        for j, aid in enumerate(page["ids"]):
            (question,) = [q for q in item["qas"] if str(q["id"]) == aid]
            check(question["question"] == page["qs"][j], "publisher question")
            a, b = page["sites"][j]
            check((a, b) == one.site(passage, question), "publisher address")
            check_source(question["question"], page["prompts"][j])
        for k in page["tiles"]:
            g = bank[k].digest
            check(g in symbols and g not in hidden and g not in terms, "never reassigned")
            hidden.add(g)
        trial = dict(spans=page["sites"], source=page["original"], tiles=page["tiles"])
        order = [("original", 0, j, False) for j in (0, 1)]
        order += [("four", turn, j, mask) for turn in range(4) for j in (0, 1) for mask in (False, True)]
        for mode, turn, j, blank in order:
            if mode == "original":
                frame = page["original"]
                left, right = page["sites"][j]
            else:
                frame, left, right = independent.reform(trial, mode, turn, j)
                check(right == left + 1 and frame[left] in page["tiles"], "addressed sign")
            x = next(questions)
            check(
                x["index"] == n and x["p"] == frame and len(x["q"]) == len(page["prompts"][j]),
                "assignment",
            )
            if blank:
                check(
                    all(bank[k] == prev.run.transfer.study.BLANK.anonymous() for k in x["q"]), "erasure"
                )
            else:
                check(x["q"] == page["prompts"][j], "prompt")
            answer = dict(
                index=n,
                group=i,
                lang=page["lang"],
                slot=j,
                mode=mode,
                turn=turn,
                blank=blank,
                start=left,
                end=right,
                target=frame[left:right],
            )
            check(next(labels) == answer, "protected label")
            n += 1
    check(
        next(questions, None) is None
        and next(labels, None) is None
        and n == info["requests"] == 18 * len(families),
        "every page",
    )
    check(
        len(hidden) == 4 * len(families) and not {bank[k].digest for k in exposed} & hidden,
        "disjoint shapes",
    )
    pixels = prev.Thumbnail(compiled=False)(bank)
    keys = {bytes(pixels[k]) for k, g in enumerate(bank) if g.digest in hidden}
    check(len(keys) == len(hidden) and not {bytes(pixels[k]) for k in exposed} & keys, "measured shapes")
    return dict(
        families=len(families),
        signs=len(hidden),
        paragraphs=len(texts),
        rows=n,
        earlier_signs=len(terms),
    )


def identify(pin):
    return dict(
        freeze=pin,
        code=sha(__file__),
        audit=sha(independent.__file__),
        verifier={name: sha(name) for name in independent.CODE},
    )


def main(key, pin):
    t = perf_counter()
    service = prev.cpu()
    report = emission.SESSIONS[key].PUBLIC / "verified.json"
    check(not report.exists(), "new verification")
    answers, inputs = check_ink(key, pin)
    groups = check_groups(key, inputs)
    check(groups["rows"] == answers["requests"], "counts")
    cost = prev.receipt(service, t)
    check(cost["seconds"] < 5400 and not cost["swap_bytes"], "cost")
    write(report, dict(**identify(pin), answers=answers, groups=groups, cost=cost))
    print(sha(report), answers, groups, cost)


def verified(key, pin, checked):
    path = emission.SESSIONS[key].PUBLIC / "verified.json"
    check(sha(path) == checked, "external check")
    info = read(path)
    check(all(info[k] == v for k, v in identify(pin).items()), "authenticated provenance")
    return emission.sealed(key, pin)


if __name__ == "__main__":
    main(*sys.argv[1:])
