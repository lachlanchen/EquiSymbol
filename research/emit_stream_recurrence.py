"""Recover masked picture addresses on both alphabets, without the target file."""

from __future__ import annotations

import sys
import time
from itertools import chain
from zipfile import ZipFile
from dataclasses import asdict
import numpy as np

from radial.stream_actions import Alphabet
from radial.stream_exchange import loads, dumps
from radial.stream_folio import Folio
from radial.stream_tape import Joint
from radial.stream_recurrence import RecurrentSign, combine, ordered_unique, ranked
from research.stream_bronze import PUBLIC, LOCAL, sha, read, write, safe, language, digest, receipt, art
from research.stream_recurring_trials import ARCHIVE, QUERY, check
from research.train_stream_recurrence import FIT, MODEL, SOURCE, PLAN, signature
from research.stream_exam_kit import load_rows, save_rows

PANEL = "dd666899b673886e908817bef120caf037e59b934d572d84ecd124f2a0ed0cf1"
OUT = PUBLIC / "freeze.json"
RAW = LOCAL / "rankings.jsonl.gz"
ARMS = ("pooled", "first", "exchange", "product", "frequency", "count", "neural")


def fitted(pin):
    if not pin or sha(FIT) != pin:
        raise ValueError("External sign law pin required")
    h = read(FIT)
    if (
        h["inputs"] != signature()
        or h["material"] != SOURCE
        or h["law"] != PLAN
        or h["cost"]["swap_bytes"]
        or h["curve"][-1]["epoch"] != 12
        or h["params"] > 1500000
    ):
        raise ValueError("Incomplete or altered fit")
    return h


def material(joint, z, row):
    docs = []
    needle = None
    for case in row["cases"]:
        payload = z.read(case["member"] + ".eqg")
        if digest(payload) != case["member"]:
            raise ValueError("damaged anonymous input")
        doc = joint.read(loads(payload, joint)).cells.strip_labels()
        if doc.fingerprint != case["surface"] or len(doc) != case["cells"]:
            raise ValueError("input changed")
        same = next(x for x in doc.cells if x.digest == row["shape"])
        if needle and needle != same:
            raise ValueError("nonidentical images")
        needle = same
        docs.append(doc)
    return docs, needle


def donors(k, rows, allwindows):
    windows = allwindows[k]
    result = [windows[0]]
    used = []
    if len(windows) == 1:
        return result, used
    for donor in chain(range(k + 1, len(rows)), range(k)):
        if len(rows[donor]["cases"]) < 2:
            continue
        for j, window in enumerate(allwindows[donor]):
            if window not in result:
                result.append(window)
                used.append([donor, j])
                if len(result) == len(windows):
                    return result, used
    raise ValueError("too few distinct donors")


def report(model, scores):
    ids = ranked(scores, 5)
    text, paths = model.decode(ids)
    return dict(
        text="".join(text),
        carrier=paths.hex(),
        ties=int((scores == scores[ids[0]]).sum()),
        margin=float(scores[ids[0]] - scores[ids[1]]),
    )


def trial(model, joint, partner, rows, allwindows, k, z, alternate, freq):
    row = rows[k]
    docs, needle = material(joint, z, row)
    base = ordered_unique(allwindows[k])
    canonical = sorted(base)
    ptr = {x: i for i, x in enumerate(canonical)}
    windows = [ptr[x] for x in base]
    if len(base) > 128:
        raise ValueError("more windows than test inscriptions")
    cp, np_, lp = model.logs(canonical)
    swap, used = donors(k, rows, allwindows)
    other = model.logs(sorted(swap))[-1]
    vectors = (
        combine(lp, model.logprior),
        lp[windows[0]],
        combine(other, model.logprior),
        combine(lp, model.logprior, False),
        freq,
        combine(cp, model.logprior),
        combine(np_, model.logprior),
    )
    answers = {a: report(model, v) for a, v in zip(ARMS, vectors, strict=True)}
    obs = model.suggest(joint, docs, needle)
    assert answers["pooled"]["carrier"] == obs.paths.hex() and answers["pooled"]["text"] == "".join(
        obs.ranked
    )
    # The same prior and word distributions, with a different frame and order.
    another = next(g for g in alternate if all(g not in doc.cells for doc in docs))
    changed = [Folio(tuple(another if x == needle else x for x in doc.cells)) for doc in docs]
    second = model.suggest(joint, [*reversed(changed), changed[0]], another)
    if (obs.ranked, obs.paths, obs.scores, obs.unique) != (
        second.ranked,
        second.paths,
        second.scores,
        second.unique,
    ):
        raise ValueError("Signature changed under duplicate, reversal or shape permutation")
    transfers = []
    for page in docs:
        updated = model.preview(page, needle, obs)
        assert updated.strip_labels() == page
        assert all(c.text is None for c in updated.cells)
        assert all((c.suggested == obs.ranked[0]) == (c.anonymous() == needle) for c in updated.cells)
        wire = dumps(partner.encode(updated))
        assert partner.read(loads(wire, partner)).cells.strip_labels() == page
        transfers.append(digest(wire))
    return dict(
        id=k,
        shape=needle.digest,
        swapped=another.digest,
        unique=obs.unique,
        slots=[asdict(e) for e in obs.evidence],
        projection=obs.projection.fingerprint,
        documents=transfers,
        donors=used,
        arms=answers,
        isolated=[report(model, lp[ptr[j.window]]) for j in obs.evidence],
    )


def main(pin, panel):
    start = time.perf_counter()
    cg = safe()
    if panel != PANEL or OUT.exists():
        raise ValueError("new registered panel required")
    study = check(panel)
    h = fitted(pin)
    model = RecurrentSign.load(MODEL, h["model"])
    with np.load(MODEL / "counts.npz", allow_pickle=False) as m:
        freq = np.bincount(m["windows"][:, -1], minlength=len(model.labels)).astype("f8")
    rows = list(load_rows(QUERY, study["queries"]))
    _, joint = language()
    partner = Joint(Alphabet.qwen(joint.alphabet.spelling))
    images = list(art().values())
    readouts = []
    allwindows = []
    with ZipFile(ARCHIVE) as z:
        for k, r in enumerate(rows):
            assert k == r["id"]
            docs, g = material(joint, z, r)
            ev = model.observe(joint, docs, g)
            assert len(ev) == len(docs)
            allwindows.append(ordered_unique(w.window for w in ev))
        print("checked", len(rows), round(time.perf_counter() - start, 2))
        for k in range(len(rows)):
            readouts.append(trial(model, joint, partner, rows, allwindows, k, z, images, freq))
            if (k + 1) % 100 == 0:
                print("emitted", k + 1, round(time.perf_counter() - start, 2))
    assert sum(len(r["documents"]) for r in readouts) == study["questions"]
    write(
        OUT,
        dict(
            fit=pin,
            panel=panel,
            code=sha(__file__),
            inputs=signature(),
            files={RAW.name: save_rows(RAW, readouts)},
            count=len(readouts),
            matched_order_and_pixels=len(readouts),
            docs=study["questions"],
            cost=receipt(cg, start),
        ),
    )
    print("sealed", sha(OUT), read(OUT)["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
