"""Check every supplied glyph, grade both original photographs, and resample questions."""

from collections import defaultdict
import sys
from zipfile import ZipFile
import numpy as np
from . import emit as e
from .train import OUT, OLD, HERE, start, press, c
from research.visible_answer import independent as ind
from research.visible_answer.supervision import short, targets

SEED = 1200409
N = 10_000
NEW = press.TEST[2:]
VIEWS = (*press.TEST, "all_new")
TESTS = (("prints", "original"), ("predict", "original"), ("predict", "prints"))


def valid(x, s, g, truth, hits):
    if x is None:
        return False
    a, b = x
    part = s[a:b]
    a += len(part) - len(part.lstrip())
    b -= len(part) - len(part.rstrip())
    return short(part, g, truth) and (a, b) in hits


def verify(freeze):
    record = c.read(OUT / "freeze.json", freeze)
    c.verify(record["bindings"])
    _, raw = e.previous(record["fit"])
    assert set(record["files"]) == set(e.FILES)
    for f, h in record["files"].items():
        c.check(e.DEST / f, h)
    entries = c.consume(e.DEST / e.FILES[0], record["files"][e.FILES[0]])
    roster = []
    seen = set()
    used = set()
    ap = press.Press(press.TEST)
    with ZipFile(e.DEST / e.FILES[1]) as z:
        for (addr, native, ctrl), row in zip(e.utterances(raw), entries, strict=True):
            assert {k: v for k, v in row.items() if k != "views"} == addr
            assert set(row["views"]) == set(press.TEST)
            key = (addr["mode"], addr["q"], addr["photo"])
            assert key not in seen
            seen.add(key)
            spans = {}
            for v in press.TEST:
                field = row["views"][v]
                used.add(field["input"])
                drawn = e.draw(ap, v, native)
                assert (
                    e.receive(z, field["input"]).ink == drawn
                    and len(drawn) == field["length"]
                )
                assert set(field["readers"]) == set(e.READERS)
                for method, pick in field["readers"].items():
                    left, right = pick["start"], pick["stop"]
                    used.add(pick["packet"])
                    part = e.receive(z, pick["packet"])
                    assert part.ink.fingerprint == pick["ink"]
                    if not len(drawn):
                        assert left is right is pick["mass"] is None and not len(
                            part.ink
                        )
                    else:
                        assert (
                            0 <= left < right <= len(drawn) and 0 <= pick["mass"] <= 1
                        )
                        assert part.ink.cells == drawn.cells[left:right]
                    if v == method == "original":
                        assert all(
                            pick[k] == ctrl[k]
                            for k in ("start", "stop", "mass", "packet")
                        )
                    spans[v, method] = (left, right) if len(drawn) else None
            roster.append(
                (addr, "".join(native.characters) if addr["complete"] else None, spans)
            )
            if len(seen) % 200 == 0:
                print("checked", len(seen), flush=True)
        assert len(used) == record["distinct_eqg"] == len(z.namelist())
        assert set(z.namelist()) == {h + ".eqg" for h in used}
    assert len(roster) == 1344 and ap.counts == record["cells"]
    return roster, raw, record


def keys(raw, record):
    data = c.read(
        OUT / "inputs.json", c.read(OUT / "fit.json", record["fit"])["inputs"]
    )
    saved = c.read(c.BASE / OLD / "recount.json", data[OLD + "/recount.json"])
    assert saved["score"] == data[OLD + "/result.json"]
    info = c.read(c.BASE / "print-reading/selection.json", raw["panels"])
    target = {
        r["id"]: r["answer"]
        for r in c.consume(
            c.HOME / "print-reading/test.keys.jsonl.gz", info["keys"]["test"]
        )
    }
    assert len(target) == 768
    return target, saved["evaluation"]


def make_tables(roster, target):
    full = defaultdict(dict)
    for addr, s, spans in roster:
        g, q, m, r = addr["group"], addr["q"], addr["mode"], addr["photo"]
        place = full[m, g].setdefault(q, {})
        assert r not in place
        ok = {k: False for k in spans}
        if s is not None:
            okset = set(targets(s, g, target[q]))
            assert okset == ind.acceptable(s, g == "science", target[q])
            ok = {k: valid(x, s, g, target[q], okset) for k, x in spans.items()}
        for meth in e.READERS:
            ok["all_new", meth] = all(ok[k, meth] for k in NEW)
        place[r] = ok
    return full


def count(t, x):
    a = x.astype(np.int8)
    b = t.astype(np.int8)
    v = a - b
    return dict(
        wins=int((v == 1).sum()), losses=int((v == -1).sum()), delta=float(v.mean())
    )


def columns(both):
    return {k: {r: int(both[k, r].sum()) for r in e.READERS} for k in VIEWS}


def table(block, reference):
    assert len(block) == 112 and all(
        list(q) == ["plain", "second"] for q in block.values()
    )
    a = {
        (v, k): np.asarray(
            [[r[v, k] for r in rows.values()] for rows in block.values()], bool
        )
        for v in VIEWS
        for k in e.READERS
    }
    out = {}
    both = {k: v.all(1) for k, v in a.items()}
    for j, photo in enumerate(("plain", "second", "both")):
        counts = columns(both if j == 2 else {k: v[:, j] for k, v in a.items()})
        assert counts["original"]["original"] == reference[photo]["visual"]
        assert counts["serif"]["original"] == reference[photo]["serif"]
        out[photo] = dict(
            views=counts,
            rule=reference[photo]["rule"],
            available=reference[photo]["occurs"],
        )
        assert max(max(t.values()) for t in counts.values()) <= out[photo]["available"]
    return out, both


def differences(folds):
    rng = np.random.Generator(np.random.PCG64(SEED))
    sampled = {g: rng.integers(112, size=(N, 112)) for g in e.GROUPS}
    ret = {}
    for v in VIEWS:
        ret[v] = {}
        for x, y in TESTS:
            diffs = {}
            draws = []
            for g in e.GROUPS:
                a, b = folds[g][v, x], folds[g][v, y]
                r = count(b, a)
                sample = (a.astype(int) - b.astype(int))[sampled[g]].mean(1)
                draws.append(sample)
                diffs[g] = dict(**r, ci=np.percentile(sample, [2.5, 97.5]).tolist())
            values = np.concatenate([folds[g][v, x] for g in e.GROUPS])
            controls = np.concatenate([folds[g][v, y] for g in e.GROUPS])
            diffs["balanced"] = dict(
                **count(controls, values),
                ci=np.percentile(np.mean(draws, 0), [2.5, 97.5]).tolist(),
            )
            ret[v][x + "-" + y] = diffs
    return ret


def choose(diff):
    transfer = {}
    for r in ("prints", "predict"):
        key = r + "-original"
        transfer[r] = diff["all_new"][key]["balanced"]["ci"][0] > 0 and all(
            diff["original"][key][g]["ci"][0] > -0.03 for g in e.GROUPS
        )
    latent = (
        transfer["predict"]
        and diff["all_new"]["predict-prints"]["balanced"]["ci"][0] > 0
    )
    state = "predict" if latent else ("prints" if transfer["prints"] else "original")
    return dict(transfer=transfer, latent=latent, selected=state)


def score(freeze):
    t = start()
    binding = c.pins([HERE / "score.py", OUT / "freeze.json", HERE / "emit.py"])
    roster, raw, record = verify(freeze)
    sealed = c.cost(t)
    target, control = keys(raw, record)
    cells = make_tables(roster, target)
    tabled = {}
    delta = {}
    for m in e.MODES:
        tabled[m] = {}
        both = {}
        for g in e.GROUPS:
            tabled[m][g], both[g] = table(cells[m, g], control[m][g])
        delta[m] = differences(both)
    c.verify(binding)
    print(
        c.save(
            OUT / "result.json",
            dict(
                freeze=freeze,
                bindings=binding,
                seed=SEED,
                draws=N,
                fit=record["fit"],
                verified=sealed,
                counts=tabled,
                paired=delta,
                decision=choose(delta["choice"]),
                cost=c.cost(t),
            ),
        )
    )


if __name__ == "__main__":
    score(*sys.argv[1:])
