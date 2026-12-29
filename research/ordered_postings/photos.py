"""Check every 21-column feature vector and all saved page scores."""

from base64 import b64decode
import sys
import numpy as np
from equisymbol.document_eye import index as ix, observe, postings
from research.reading_library import seal, search, fit
from . import study as x
from .study import c, b


def load(pin):
    auth = b.read("seal", pin)
    model = b.read("search", auth["search"])
    ranker = b.read("fit", model["fit"])
    directory = ix.Index(**seal.load_file(model, search.INDEX))
    scores = seal.load_file(model, search.SCORES)
    spec = c.read(b.file(ranker, fit.MODELS))
    assert spec["reader"] == model["reader"]
    trained = {k: ix.Ranker.from_record(d) for k, d in spec["models"].items()}
    rows = list(b.rows(model, search.QUERIES))
    assert len(rows) == len(directory.end) == 512
    questions = []
    for i, r in enumerate(rows):
        raw = b64decode(r["signal"], validate=True)
        assert i == r["index"] and c.digest(raw) == r["marks"]
        questions.append(np.frombuffer(raw, "<f4").reshape(-1, observe.CHANNELS))
    return directory, trained, scores, questions, rows


def main(pin):
    t, bound = x.begin(
        "photos",
        b.path("seal"),
        b.path("search"),
        b.path("fit"),
        b.R / "seal.py",
        b.R / "fit.py",
        b.R / "search.py",
        b.S / "observe.py",
    )
    directory, models, scores, queries, rows = load(pin)
    _, build = postings.compile_kernel()
    merged = postings.Merged(directory)
    drift = feature = 0.0
    visits = matches = 0
    ties = 0
    for i, q in enumerate(queries):
        expected, old = directory.features(q)
        actual, current = merged.features(q)
        assert old == current and all(old[k] == rows[i][k] for k in old)
        visits += current["visits"]
        matches += current["matches"]
        feature = max(feature, x.difference(expected, actual))
        for k, z in ix.alternatives(actual, models).items():
            drift = max(drift, x.verify(z, scores[k][i]))
        ties += int((scores["full"][i] == scores["full"][i].max()).sum() > 1)
    print("verified", len(queries), feature, drift, flush=True)
    trials = []
    for j in range(3):
        for k in x.METHODS[:: 1 if j % 2 == 0 else -1]:
            table = directory if k == "portable" else merged
            seconds = []
            for i, q in enumerate(queries):
                z, ranks, _, duration = x.time(table, q, models)
                seconds.append(duration)
                assert np.array_equal(ranks, ix.rank(scores["full"][i]))
            trials.append(dict(name=k, pass_id=j, seconds=seconds))
    elapsed = {
        k: [sum(t["seconds"]) for t in trials if t["name"] == k] for k in x.METHODS
    }
    total = x.compare(*[elapsed[k] for k in x.METHODS])
    separate = x.compare(
        *[
            [u for t in trials if t["name"] == k for u in t["seconds"]]
            for k in x.METHODS
        ]
    )
    name = "photos.gz"
    digest = c.rows(x.W / name, trials)
    assert list(c.consume(x.W / name, digest)) == trials
    x.finish(
        "photos",
        t,
        bound,
        seal=pin,
        checks=len(queries) * len(scores),
        feature_cells=len(queries) ** 2 * ix.DIM,
        feature_error=feature,
        score_error=drift,
        same_work=True,
        visits=visits,
        matches=matches,
        identical_ranks=True,
        full_top_ties=ties,
        build=build,
        workloads=elapsed,
        passes=total,
        single=separate,
        approved=total["ratio"] > 2,
        files={name: digest},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
