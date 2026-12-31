"""Two prospective comparisons on the same photographs and films."""

from collections import Counter
import sys
from zipfile import ZipFile

from research.paired_refusal import stories, recount
from . import movies, survey, study as s
from .study import c

SEED = 30270311
TRIALS = 10000
METHODS = ("paired", "unconstrained")
NAMES = {"paired": "constrained", "unconstrained": "previous"}


def closure(pin):
    outputs = s.read("responses", pin)
    panel = s.read("survey", outputs["survey"])
    assert outputs["verified"] and outputs["records"] == panel["questions"] * 4
    for k in outputs["files"]:
        s.file(outputs, k)
    assert outputs["fit"] == panel["fit"] and outputs["previous"] == s.FIRST_FIT
    return panel, outputs


def choose(item, arm):
    # The prior assessor calls either comparison with Page 'paired'.
    if "error" in item:
        return item
    return dict(
        item,
        parts={k: item["parts"][a] for k, a in (("page", "page"), ("paired", arm))},
    )


def compare(sources, responses):
    ledger = list(s.rows(responses, movies.OUT))
    aliases = list(s.rows(sources, survey.F + "labels.jsonl.gz"))
    for j, (src, gold) in enumerate(
        zip(s.rows(sources, survey.IDS), aliases, strict=True)
    ):
        key = src["id"], src["movie"]
        assert key == (gold["id"], gold["movie"])
        target = [k for k in movies.SIDES if not gold[k]["no"]]
        assert len(target) == 1 and target == [
            a for a in movies.SIDES if gold[a]["answers"]
        ]
        for i, mode in enumerate(("typed", "pictured")):
            first = 4 * j + i * 2
            pair = ledger[first : first + 2]
            assert all(
                (r["id"], r["movie"], r["mode"], r["side"]) == (*key, mode, side)
                for r, side in zip(pair, movies.SIDES, strict=True)
            )
            row = dict(id=key[0], movie=key[1], mode=mode, supported=target[0])
            for arm in ("page", *METHODS):
                row[arm] = stories.pair(pair, gold, arm)
            for x, y in zip(("page", "paired"), METHODS, strict=True):
                assert (
                    row[y]["answer"] <= row[x]["answer"]
                    and row[y]["refusal"] >= row[x]["refusal"]
                )
            yield row


def reduce(data, arm):
    return [
        dict(
            id=r["id"],
            movie=r["movie"],
            mode=r["mode"],
            supported=r["supported"],
            page=r["page"],
            paired=r[arm],
        )
        for r in data
    ]


def score(pin):
    t, b = s.begin(
        "test",
        s.R / "film_score.py",
        s.R / "movies.py",
        s.R / "survey.py",
        s.first.R / "movies.py",
        s.first.R / "stories.py",
        "research/continuing_ink/grade.py",
    )
    panel, outputs = closure(pin)
    data = list(compare(panel, outputs))
    assert len(data) == 2 * panel["questions"]
    f = "pairs.gz"
    files = {f: c.rows(s.W / f, data)}
    comparisons = {
        NAMES[k]: stories.report(reduce(data, k), seed=SEED, trials=TRIALS)
        for k in METHODS
    }
    primary = comparisons["constrained"]["pictured_all"]
    effect = primary["estimates"]
    passed = bool(effect and effect["both"]["change"][1] > 0)
    print("Pictured", primary["totals"], passed, flush=True)
    s.finish(
        "test",
        t,
        b,
        verified=True,
        survey=outputs["survey"],
        responses=pin,
        files=files,
        seed=SEED,
        trials=TRIALS,
        comparisons=comparisons,
        primary=passed,
        legend={
            "page": "original",
            "paired": "constrained within constrained, earlier rule within previous",
        },
    )


def audit(pin):
    t, b = s.begin(
        "recount",
        s.R / "film_score.py",
        s.R / "survey.py",
        s.first.R / "recount.py",
        *survey.paths(),
        "equisymbol/visible_reply.py",
        "radial/stream_folio.py",
    )
    result = s.read("test", pin)
    assert result["seed"] == SEED and result["trials"] == TRIALS and result["verified"]
    panel, outputs = closure(result["responses"])
    assert result["survey"] == outputs["survey"]
    assert [c.sha(p) for p in survey.paths()] == [
        panel["publisher"][k] for k in survey.ORDER
    ]
    sources = list(s.rows(panel, survey.IDS))
    labels = list(s.rows(panel, survey.F + "labels.jsonl.gz"))
    films = recount.publisher(survey.paths(), {r["movie"] for r in sources})
    assert len(films[0]) == panel["films"] <= 64
    pictures = Counter()
    votes = {}
    answers = list(s.rows(outputs, movies.OUT))
    overlap = Counter()
    with ZipFile(s.file(outputs, movies.PIXELS)) as z:
        for j, (q, label) in enumerate(zip(sources, labels, strict=True)):
            [(side, options)] = list(recount.labels(q, films, label))
            index = movies.SIDES.index(side)
            overlap[
                "/".join(
                    "yes" if any(a in p for a in options) else "no" for p in q["plots"]
                )
            ] += 1
            for i, mode in enumerate(("typed", "pictured")):
                rec = dict(movie=q["movie"], id=q["id"], supported=side, mode=mode)
                for method in METHODS:
                    twins = [
                        choose(answers[4 * j + i * 2 + step], method) for step in (0, 1)
                    ]
                    assert all(
                        (a["movie"], a["id"], a["mode"], a["side"])
                        == (q["movie"], q["id"], mode, k)
                        for a, k in zip(twins, movies.SIDES, strict=True)
                    )
                    frequency = Counter()
                    reads = [recount.read(a, z, frequency) for a in twins]
                    for digit, arm in enumerate(["page", method]):
                        ballot = recount.ballot(
                            reads[index][digit], reads[1 - index][digit], options
                        )
                        if arm in rec:
                            assert rec[arm] == ballot
                            continue
                        rec[arm] = ballot
                        pictures[arm] += frequency["page" if digit == 0 else "paired"]
                key = (q["id"], mode)
                assert key not in votes
                votes[key] = rec
    stored = list(s.rows(result, "pairs.gz"))
    assert len(stored) == len(votes) == 2 * panel["questions"]
    for row in stored:
        assert votes.pop((row["id"], row["mode"])) == row
    assert not votes
    checked = {}
    for arm in METHODS:
        checked[NAMES[arm]] = recount.verify(
            reduce(stored, arm), result["comparisons"][NAMES[arm]], SEED, TRIALS
        )
    x = result["comparisons"]["constrained"]["pictured_all"]
    assert (x["films"] >= 24 and x["estimates"]["both"]["change"][1] > 0) == result[
        "primary"
    ]
    s.finish(
        "recount",
        t,
        b,
        verified=True,
        test=pin,
        photos=pictures,
        checked=checked,
        rows=len(stored),
        literal_presence=overlap,
        primary=result["primary"],
    )


if __name__ == "__main__":
    {"score": score, "audit": audit}[sys.argv[1]](*sys.argv[2:])
