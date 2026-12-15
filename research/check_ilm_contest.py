"""Independent replay of pixels, selected interval, score and terminal edge."""

from collections import Counter
from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import sys
from research import emit_ilm_contest as emission, check_external_drawing as base
from research.ilm_biography_data import check, read, write, sha

prev = base.prev
PATH = emission.PUBLIC / "verified.json"


def check_ink(key, release):
    data, report, folder, answers = emission.saved(key, release)
    steps = Counter()
    recovered = set()
    largest = 0.0
    tiles = ties = questions = 0
    with ExitStack() as stack:
        store = stack.enter_context(ZipFile(folder / "answers.zip"))
        files = {k: stack.enter_context((folder / (k + ".logits")).open("rb")) for k in emission.ARMS}
        for row, (spec, q, p) in zip(answers, data.inputs(emission.PINS[key]), strict=True):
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
    )


def identity(pin):
    return dict(freeze=pin, code=sha(__file__), prior=base.identify(pin))


def main(pin):
    start = perf_counter()
    root = prev.cpu()
    check(not PATH.exists(), "one audit")
    r = emission.sealed(pin)
    answers = {k: check_ink(k, r) for k in emission.PINS}
    counts = prev.receipt(root, start)
    write(PATH, dict(**identity(pin), answers=answers, cost=counts))
    print(sha(PATH), answers, counts)


def verified(pin, checkpin):
    check(sha(PATH) == checkpin, "audit")
    doc = read(PATH)
    check(all(doc[k] == v for k, v in identity(pin).items()), "verifier")
    return emission.sealed(pin)


if __name__ == "__main__":
    main(*sys.argv[1:])
