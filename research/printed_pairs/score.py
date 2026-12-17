"""Reconstruct source regions, glyph evidence and spellings from a closed answer archive."""

from contextlib import ExitStack
from itertools import product
from time import perf_counter
from pathlib import Path
from zipfile import ZipFile
import json
import sys
import struct
import os
import numpy as np
from research.context_words import reserve as older
from research.glyph_law.inputs import receipt, bounds
from research.reading_confirmation import questions as judge
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import write, sha, read
from research.visual_reading import replay
from . import observe as obs, sources as s

LANG = s.q.r.BILINGUAL
FACES = s.q.r.VIEWS
QUALITY = s.VIEWS
ROUTES = obs.ROUTES
TARGET = s.PUBLIC / "result.json"
MARKS = s.HOME / "scores.jsonl.gz"
SEED = 617820
FEATURES = ("exact", "spelling", "both_criteria", "failure", "unmapped", "both_locations")


def checked(pin):
    receipt = obs.closed(pin)
    declared = s.verify(receipt["bindings"]["sources"])
    rows = list(load_rows(obs.HERE / obs.LEDGER, receipt["files"][obs.LEDGER]))
    used = set()
    for x, src in zip(rows, s.cases(declared), strict=True):
        assert x == src | dict(arms=x["arms"]) and set(x["arms"]) == set(ROUTES)
        for key, item in x["arms"].items():
            assert item["ns"]["total"] > 0
            reply = item["reply"]
            if not reply["error"]:
                assert item["query"] and reply["scan"]
                if key in ("point", "paired", "erased"):
                    assert sum(v for k, v in item["ns"].items() if k != "total") == item["ns"]["total"]
                    assert (key == "point") == (item["interval"] is None)
            used.update(
                v
                for v in (item["query"], *(reply.get(name) for name in ("visual", "evidence", "scan")))
                if v
            )
    assert len(rows) == receipt["requests"] and len(rows) * len(ROUTES) == receipt["calls"]
    with ZipFile(obs.HERE / obs.ARCHIVE) as z:
        assert used == set(z.namelist()) and len(used) == len(z.namelist())
        for f in used:
            assert s.digest(z.read(f)) == f
    return rows, receipt


def miss():
    return dict(exact=False, spelling=False, both_criteria=False, failure=True, unmapped=False)


def unmatched_question(b):
    # A complete question can exceed the 96-cell answer window.
    (n,) = struct.unpack_from("<I", b)
    if not 0 < n <= 960:
        raise ValueError("Unexpected reading length")
    at = 4
    marks = []
    for _ in range(n):
        w, h = struct.unpack_from("<II", b, at)
        end = at + 8 + 4 * w * h
        marks.append(replay.Glyph(w, h, b[at + 8 : end]))
        at = end
    q = replay.Folio(tuple(marks))
    assert at == len(b) and obs.m.run.original.serialize(q) == b
    return q


def score_one(arm, reply, query, expected, png, layout, passage, truth, j, get, cache):
    if reply["error"] == "camera" or reply["error"] == "question":
        assert reply["reason"] and "left" not in reply
        return miss()
    assert query is not None and reply["question"] == query.fingerprint and len(query) == reply["length"]
    if arm == "typed":
        assert expected == query
    key = reply["scan"], len(query), j
    if key not in cache:
        # One target per optical pass because the two questions can have different widths.
        trace = json.loads(get(reply["scan"]))
        cache[key] = replay.inspect_route(png, None, layout, [len(query)], [truth[j]], trace)
    obs_ink, working, where, possible = cache[key]
    visible = {i for i, x in enumerate(layout) if x.visible}
    r = replay.local_score(
        reply,
        (obs_ink, working, where, lambda slot: possible(0)),
        True,
        query,
        j,
        passage,
        truth[j],
        visible,
        get,
    )
    return {k: bool(r[k]) for k in FEATURES[:3]} | dict(
        failure=bool(r["failed"]),
        unmapped=not r["failed"] and (r["holes"] > 0 or reply["spelling"] is None),
    )


def assess(rows, header):
    _, docs = s.q.inputs(s.PREVIOUS)
    p = read(s.q.LEDGER)
    r = s.q.r
    assert sha(r.OUT) == read(s.q.OUT)["bindings"]["selection"] and sha(r.Y) == read(r.OUT)["targets"]
    truth = {x["id"]: x for x in read(r.Y)}
    old = obs.previous.prior(header["bindings"]["native"], docs, "bound")
    fonts = {(k, f): older.printer(k, f) for k in ("en", "zh") for f in FACES}
    check = []
    with ExitStack() as files:
        source = files.enter_context(ZipFile(s.PAGES))
        out = files.enter_context(ZipFile(obs.HERE / obs.ARCHIVE))
        earlier = {
            k: files.enter_context(ZipFile(obs.previous.emit.archive("fresh", k)))
            for k in ("answers", "crops")
        }

        def get(key):
            return out.read(key)

        def lookup(side, kind, key):
            if not key:
                return None
            b = get(key) if side else earlier[kind].read(key)
            assert key == s.digest(b)
            return b

        tag = None
        cache = {}
        for index, row in enumerate(rows):
            i, f, j = row["article"], row["face"], row["slot"]
            doc = docs[i]
            assert doc["id"] == row["id"] == p[i]["id"] and doc["key"] == row["key"]
            assert p[i][f] == row["source"]
            texts = doc["questions"]
            if tag != (i, f):
                tag = i, f
                cache = {}
                viewed, layout = fonts[s.q.prompt(doc)["key"][:2], f].print(doc["passage"])
                png = source.read(row["source"])
                assert s.digest(png) == row["source"] and png == s.printer.old.encode(viewed, "clean")
                h = truth[doc["id"]]
                assert h["key"] == row["key"]
                typed = [judge.BookInput("trained").stream(q).blind().visual for q in texts]
            grades = {}
            for k in ROUTES:
                answer = row["arms"][k]
                reply = answer["reply"]
                q = unmatched_question(get(answer["query"])) if answer["query"] else None
                if k == "typed":
                    check.append(obs.previous.traces.equivalent(old[row["id"], f, j], reply, lookup))
                grades[k] = score_one(
                    k, reply, q, typed[j], png, layout, doc["passage"], h["targets"], j, get, cache
                )
            if (index + 1) % 256 == 0:
                print("recovered", index + 1, flush=True)
            yield {k: v for k, v in row.items() if k != "arms"} | dict(
                grades=grades, typed_earlier=check[-1]
            )


def cube(grades, key):
    items = [x for x in grades if x["key"] == key]
    ids = sorted(set(x["article"] for x in items))
    assert len(ids) > 0 and len(items) == len(ids) * 8
    values = {(x["article"], x["face"], x["quality"], x["slot"]): x["grades"] for x in items}
    measurements = np.array(
        [
            [
                [
                    [
                        [[int(values[i, f, v, j][a][k]) for k in FEATURES[:-1]] for a in ROUTES]
                        for j in range(2)
                    ]
                    for v in QUALITY
                ]
                for f in FACES
            ]
            for i in ids
        ],
        dtype=np.float64,
    )
    assert measurements.shape == (len(ids), 2, 2, 2, 5, 5)
    both = measurements[..., 0].prod(axis=3, keepdims=True)
    return np.concatenate((measurements, np.repeat(both[..., None], 2, axis=3)), axis=-1)


def summaries(x):
    # Sum both-question successes once per pair.
    y = x.reshape(-1, len(ROUTES), len(FEATURES))
    n = len(y)
    return {
        a: dict(
            questions=n,
            pairs=n // 2,
            **{
                k: int(total) // (2 if k == "both_locations" else 1)
                for k, total in zip(FEATURES, r.sum(0), strict=True)
            },
        )
        for a, r in zip(ROUTES, y.transpose(1, 0, 2), strict=True)
    }


def contrasts(mean, draws):
    assert mean.shape == (5, 6) and draws.shape == (10000, 5, 6)
    results = {}
    for a, b in product(("point", "paired"), ROUTES):
        if b == a or (a == "point" and b == "paired"):
            continue
        i, j = ROUTES.index(a), ROUTES.index(b)
        gains = mean[i] - mean[j]
        ci = np.quantile(draws[:, i] - draws[:, j], [0.025, 0.975], axis=0)
        results[a + "-" + b] = {
            k: [float(v), float(lo), float(hi)]
            for k, v, (lo, hi) in zip(FEATURES, gains, ci.T, strict=True)
        }
    return results


def reduce(grades, inventory):
    rng = np.random.Generator(np.random.PCG64(SEED))
    logs = {}
    main = []
    for k in s.q.r.NAMES:
        x = cube(grades, k)
        ids = rng.integers(len(x), size=(10000, len(x)))
        # The same resampled articles contribute every method, question and image condition.
        w = np.array([np.bincount(row, minlength=len(x)) for row in ids]) / len(x)

        def stats(t):
            raw = t.reshape(len(x), -1, 5, 6).mean(1)
            draws = (w @ raw.reshape(len(x), 30)).reshape(len(w), 5, 6)
            return raw.mean(0), draws

        def view(t):
            return dict(counts=summaries(t), contrasts=contrasts(*stats(t)))

        logs[k] = dict(
            articles=len(x),
            all=view(x),
            face={f: view(x[:, j]) for j, f in enumerate(FACES)},
            quality={v: view(x[:, :, j]) for j, v in enumerate(QUALITY)},
            crossed={
                f + "-" + v: view(x[:, i, j]) for i, f in enumerate(FACES) for j, v in enumerate(QUALITY)
            },
        )
        if k in LANG:
            main.append(stats(x))
    assert len(main) == 2
    gains = contrasts(*(np.mean(np.stack(a), axis=0) for a in zip(*main, strict=True)))
    qualified = {}
    for mode in ("point", "paired"):
        keep = gains[mode + "-typed"]
        groups = {
            k + "-" + v + "-" + metric: logs[k]["quality"][v]["contrasts"][mode + "-typed"][metric][0]
            for k, v, metric in product(LANG, QUALITY, FEATURES[:2])
        }
        conditions = dict(
            same_parameters=inventory[0] == inventory[1],
            improves_original=gains[mode + "-original"]["exact"][1] > 0,
            requires_question=gains[mode + "-erased"]["exact"][1] > 0,
            retains_location=keep["exact"][1] >= -0.03,
            retains_spelling=keep["spelling"][1] >= -0.03,
            each_subset=min(groups.values()) >= -0.05,
        )
        qualified[mode] = dict(conditions=conditions, changes=groups, passes=all(conditions.values()))
    uncertainty = gains["paired-point"]["exact"][1] > 0
    hard, soft = [qualified[k]["passes"] for k in ("point", "paired")]
    choice = "paired" if soft and (uncertainty or not hard) else "point" if hard else None
    return dict(
        strata=logs,
        bilingual=gains,
        tests=qualified,
        uncertainty=uncertainty,
        eligible_for_replay=choice,
    )


def costs(rows):
    measures = {}
    for k in ROUTES:
        y = [x["arms"][k] for x in rows]
        widths = [a["interval"] for a in y if a["interval"] is not None]
        sizes = [a["fields"] for a in y]
        band = None
        if widths:
            band = {f: sum(u[f] for u in widths) for f in ("n", "sum", "below_1e_3", "above_1e_2")}
            band.update(maximum=max(u["maximum"] for u in widths), mean=band["sum"] / band["n"])
        stats = {
            j: obs.m.summary([v["ns"][j] for v in y if j in v["ns"]])
            for j in ("total", "camera", "matching", "reader")
        }
        measures[k] = dict(
            ns=stats, intervals=band, fields=max(sizes), seconds=sum(v["ns"]["total"] for v in y) / 1e9
        )
    return measures


def main(pin):
    start = perf_counter()
    root = bounds(8, False)
    os.umask(0o077)
    assert not TARGET.exists() and not MARKS.exists()
    rows, r = checked(pin)
    outcomes = list(assess(rows, r))
    assert len(rows) == len(outcomes)
    x = save_rows(MARKS, outcomes)
    assert outcomes == list(load_rows(MARKS, x))
    parity = obs.previous.tally([dict(comparison=[y["typed_earlier"]]) for y in outcomes])
    stats = reduce(outcomes, (r["inventory"]["total"], r["bindings"]["system"]["inventory"]["total"]))
    result = dict(
        freeze=pin,
        programs={
            str(Path(k).resolve().relative_to(Path.cwd())): sha(k)
            for k in (
                __file__,
                judge.__file__,
                replay.__file__,
                replay.verify.__file__,
                replay.original.__file__,
            )
        },
        seed=SEED,
        draws=10000,
        earlier=parity,
        measures=costs(rows),
        outcomes=x,
        **stats,
    )
    assert obs.closed(pin) == r
    result["cost"] = receipt(root, start)
    assert perf_counter() - start < 7200
    write(TARGET, result)
    print(parity, stats["eligible_for_replay"], sha(TARGET), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
