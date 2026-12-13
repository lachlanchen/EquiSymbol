"""Compile single and multiple visual centres. Tune only with development drawings."""

from __future__ import annotations
from dataclasses import asdict, replace
from time import perf_counter
import sys
import numpy as np

from radial.glyph_sign import PRINT
from radial.stream_variants import (
    Choice,
    Confidence,
    Inventory,
    encode,
    denominator,
    summary,
    combine,
    coverage,
)
from research import grade_stream_open_sign as prior
from research import train_stream_open_sign as trained
from research.stream_open_sign_data import read, sha, write, verify, OUT, LOCAL
from research.emit_stream_inline import cpu, receipt

SOURCE = OUT / "variants"
FILES = LOCAL / "variants"
PLAN = SOURCE / "design.md"
FIT = SOURCE / "fit.json"
PIN = "293f062a4717b4ec81cda6212eeb487d88ebf89be232be322085248c25a10d08"
EYE = "856b560e543394dc23cb3cbf858afe120fde4cedbe78ec3ba44b749cea6d00fb"
STATES = {
    "dev": "084be86f487a4a2f575a2796bd26cd4040246615bb24cc808289031efef12da2",
    "test": "607547b11c099024520dd587c71e313ef195f07744455fc9fd8de3c3d38b2116",
}
PARTS = {"dev": "deployment", "test": "test"}
CANDIDATES = [Choice(name, a / 4) for name, count in (("one", 5), ("many", 4)) for a in range(count)]
SCALES = (24, 36, 48, 64)
FLOORS = (None, *(i / 20 for i in range(-1, 13)))
STEP = 96


def signatures():
    return {
        p: sha(p)
        for p in (
            "research/fit_stream_variants.py",
            "radial/stream_variants.py",
            "research/stream_open_sign_data.py",
            "research/grade_stream_open_sign.py",
            "research/train_stream_open_sign.py",
            "radial/stream_open_sign.py",
            "radial/glyph_sign.py",
        )
    }


def original(part):
    assert __debug__ and sha(PLAN) == PIN
    verify(trained.INPUT)
    state = prior.emit.seal(PARTS[part])
    assert sha(state) == STATES[part]
    info = read(state)
    assert info["fits"]["all"] == EYE and info["phase"] == PARTS[part]
    training = trained.reviewed("all", EYE)
    assert sha(LOCAL / "all.table.npy") == training["head"]
    for name in (
        ["all-dev.npz", "all-supports.npy", "all-dictionary.npz"] if part == "dev" else ["all-test.npz"]
    ):
        assert sha(LOCAL / name) == info["files"][name]
    with np.load(prior.emit.BASE) as b:
        bank = dict(b)
    return bank


def compile_codes(bank):
    order = np.load(LOCAL / "full-mapping.npy")
    ids = bank["classes"]
    assert len(np.unique(ids)) == len(ids) == 12480 and len(np.unique(order)) == len(order) == 13331
    pointer = {int(k): i for i, k in enumerate(order)}
    row = np.array([pointer[int(k)] for k in ids])
    extra = np.flatnonzero(~np.isin(order, ids))
    full = np.load(LOCAL / "full.npz")
    obs = bank["items"]
    widths = np.diff(bank["offsets"])
    assert len(obs) == 249524 and np.array_equal(full["rows"], np.arange(len(obs)))
    assert np.array_equal(np.sort(obs), full["rows"])
    assert np.array_equal(order[full["labels"][obs]], np.repeat(ids, widths))
    proxy = np.load(LOCAL / "all.table.npy")
    z = np.load(LOCAL / "all-supports.npy")[obs]
    assert proxy.shape == (13331, 128) and z.shape == (249524, 128)
    for name, k in [("one", 1), ("many", 4)]:
        p = FILES / (name + ".eqv")
        data = encode(z, bank["offsets"], proxy[row], proxy[extra], k)
        with p.open("xb") as out:
            out.write(data)
        print(name, len(data), flush=True)


def inventories():
    return {name: Inventory((FILES / (name + ".eqv")).read_bytes()) for name in ("one", "many")}


def rank_all(features, tables):
    rows = []
    for start in range(0, len(features), STEP):
        x = features[start : start + STEP]
        proxy, center, _ = tables["one"].parts(x)
        _, many, _ = tables["many"].parts(x)
        variants = {"one": center, "many": many}
        alternatives = [combine(proxy, variants[c.mode], c.classifier).argmax(1) for c in CANDIDATES]
        rows.append(np.stack(alternatives))
    return np.concatenate(rows, axis=1)


def signals(table, selected, z, scales):
    outcomes = []
    for start in range(0, len(z), STEP):
        direct, raw, extra = table.parts(z[start : start + STEP])
        scores = combine(direct, raw, selected.classifier)
        slot, best, second = summary(scores)
        row = {"slot": slot, "best": best, "second": second}
        for s in scales:
            row[f"inside{s}"], row[f"outside{s}"] = denominator(scores, extra, best, s)
        outcomes.append(row)
    return {name: np.concatenate([x[name] for x in outcomes]) for name in outcomes[0]}


def threshold(value, ok, missing, eligible):
    index = np.flatnonzero(eligible)
    if not len(index):
        return None, (0, 0, 0)
    ix = index[np.argsort(-value[index], kind="stable")]
    good = np.cumsum(ok[ix])
    unseen = np.cumsum(missing[ix])
    n = np.arange(1, len(ix) + 1)
    end = np.r_[value[ix][:-1] > value[ix][1:], True]
    passing = np.flatnonzero((100 * good >= 95 * n) & (unseen <= 5) & end)
    if not len(passing):
        return None, (0, 0, 0)
    t = passing[-1]
    return float(value[ix[t]]), (int(n[t]), int(good[t]), -int(unseen[t]))


def decision(signals, rule, n, historical, kind):
    p = coverage(
        signals[f"inside{rule.scale}"],
        signals[f"outside{rule.scale}"],
        signals["best"],
        n,
        historical,
        rule,
    )
    eligible = (kind < PRINT) & (signals["best"] > signals["second"])
    return p, eligible


def calibrate(raw, n, history, kind, labels):
    ok = raw["slot"] == labels
    missing = labels < 0
    choices = []
    ranks = []
    for s in SCALES:
        for printed in (False, True):
            for absent in FLOORS:
                rule = Confidence(s, printed, absent)
                p, eligible = decision(raw, rule, n, history, kind)
                t, key = threshold(p, ok, missing, eligible)
                choices.append(
                    dict(
                        rule=asdict(replace(rule, threshold=t)),
                        accepted=key[0],
                        correct=key[1],
                        missing=-key[2],
                    )
                )
                ranks.append(key)
    best = max(range(len(ranks)), key=ranks.__getitem__)
    return choices[best], choices


def fit(pin):
    t = perf_counter()
    job = cpu()
    assert not FIT.exists() and pin == PIN
    files = signatures()
    bank = original("dev")
    FILES.mkdir(exist_ok=False)
    phase = perf_counter()
    compile_codes(bank)
    build = perf_counter() - phase
    tables = inventories()
    assert np.array_equal(tables["one"].keys, tables["many"].keys)
    keys = prior.query_labels("dev", bank)
    z, kind, historical = prior.independent_scores("all", "dev")
    assert len(z) == len(keys["label"]) == 13707
    phase = perf_counter()
    winners = rank_all(z, tables)
    hits = (winners == keys["label"][None, :]).sum(1)
    selected = CANDIDATES[int(hits.argmax())]
    print("development", hits.tolist(), selected, flush=True)
    table = tables[selected.mode]
    metrics = signals(table, selected, z, SCALES)
    assert np.array_equal(metrics["slot"], winners[hits.argmax()])
    chosen, grid = calibrate(metrics, table.n, historical, kind, keys["label"])
    print("confidence", chosen, flush=True)
    np.savez(FILES / "dev.npz", rank=winners, **metrics)
    times = {"compile": build, "development": perf_counter() - phase}
    assert signatures() == files
    info = {
        k: dict(centers=v.count, classes=v.n, bytes=v.size, arrays=v.loaded_bytes)
        for k, v in tables.items()
    }
    write(
        FIT,
        dict(
            design=PIN,
            bindings=files,
            inputs=trained.INPUT,
            eye=EYE,
            states=STATES["dev"],
            inventory=info,
            files={p.name: sha(p) for p in sorted(FILES.iterdir())},
            n=len(z),
            missing=int(keys["missing"].sum()),
            scores=[dict(choice=asdict(c), hits=int(h)) for c, h in zip(CANDIDATES, hits, strict=True)],
            selected=asdict(selected),
            confidence=chosen,
            alternatives=grid,
            seconds=times,
            cost=receipt(job, t),
        ),
    )
    print(sha(FIT), flush=True)


def restore(pin):
    assert sha(FIT) == pin and sha(PLAN) == PIN
    q = read(FIT)
    assert q["design"] == PIN and q["bindings"] == signatures() and q["eye"] == EYE
    assert all(sha(FILES / f) == h for f, h in q["files"].items())
    return Choice(**q["selected"]), Confidence(**q["confidence"]["rule"])


if __name__ == "__main__":
    fit(sys.argv[1])
