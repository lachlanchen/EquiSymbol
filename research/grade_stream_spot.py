"""Reconstruct all 640 requests, then measure replacement of only the first pass."""

from __future__ import annotations
import sys
import time
from collections import Counter, defaultdict
import numpy as np
import torch
from radial.stream_folio import Folio
from radial.stream_local_words import Line
from radial.stream_spot import Span
from radial.stream_indication import reading
from radial.stream_edition import portfolio, entry, bind_plain, bind_page
from radial.stream_illustrated_writer import TITLES, ANSWERS, image, camera_pieces
from research.stream_illustrated_panel import validate, private
from research.stream_spot_panel import PUB, HOME, ROWS, OLD, VIEWS, sealed
from research.emit_stream_spot import (
    ARMS,
    Model,
    FREEZE,
    DEPLOY,
    bind,
    location,
    cases,
    load,
    h,
    sha,
    read,
    write,
    capture,
    intake,
    save_rows,
)
from research.grade_stream_illustrated import same_json, same_raster, replay, reopen, earned, METRICS
from research.emit_stream_inline import cpu, receipt

SEED = 20270103
RESULT = PUB / "result.json"
SCORES = HOME / "scores.jsonl.gz"
FULL = ("direct", "drawing")


def close(pin):
    if not __debug__ or not pin or pin != sha(FREEZE):
        raise ValueError("External emission hash required")
    r = read(FREEZE)
    p = r["settings"]
    assert p == bind(p["panel"], p["choice"]) and h(str(sorted(p.items()))) == r["contract"]
    requests = cases(p["panel"])
    assert len(r["logs"]) == len(requests) == 640
    for i, (t, _) in enumerate(requests):
        assert r["logs"][i] == sha(location(i)[1])
        snapshot = load(i, r["contract"], t)
        for k, z in snapshot["results"].items():
            assert z["call"] and z["title"]
            if t["route"] in FULL:
                replayed = z.get("reuse")
                if replayed is not None:
                    u = snapshot["results"][replayed]
                    assert (
                        ARMS.index(replayed) < ARMS.index(k)
                        and (u["found"], u["entry"]) == (z["found"], z["entry"])
                        and "reply" not in z
                    )
                    z = u
                assert all(
                    z["reply"][field] is not None
                    for field in ("page", "visual", "answer", "illustrations")
                )
            else:
                assert not set(z) & {"reuse", "reply"}
    return r, requests


def key():
    p = validate(OLD)["samples"]["reserve"]
    f = private("reserve", "key")
    assert sha(f) == p["key"]
    rows = read(f)
    for s, t in zip(rows, p["cases"], strict=True):
        assert (s["family"], s["id"], s["targets"]) == (t["family"], t["id"], t["target_sha"])
    assert len(rows) == 128
    return rows


def get_page(a, meta, r, truth):
    assert r["id"] == meta["id"] == truth["id"]
    page = a.model.shelf.lookup(r["head"])
    assert page.head == r["head"] == truth["raw"]["c"] and page.group == meta["group"] == truth["family"]
    assert h(page.text()) == truth["page"]
    tone = truth["mandarin"]
    assert tone in [s["facts"].get("Mandarin") for s in page.sections if s["source"] == "unihan"]
    wanted = [image(a.model.shelf, x) for x in truth["items"]]
    assert [g.digest for g in wanted] == truth["targets"] and all(
        x in page.pictures for x in truth["items"]
    )
    if meta["reverse"]:
        wanted.reverse()
    return page, tone, wanted


def consult(a, k, q, z):
    log = z["call"]
    if k == "spell":
        b = bind_plain(a.model.codec.encode, *camera_pieces(q), title=True)
        r = replay(a.joint, b, Folio(()), log, z["title"], TITLES)
        literal = r.raw if r.stop == "eos" and r.valid_utf8 else None
        method = r.stop
    else:
        w = log["selected"]
        assert w["field"] in ("question", "subject") and log["representation"] == k
        take = q.query if w["field"] == "question" else q.seen
        lo, hi = w["begin"], w["end"]
        assert (w["field"] == "question" or q.question) and 0 <= lo < hi <= len(take.folio)
        assert 1.000001 >= w["probability"] >= w["next_probability"] >= 0.0
        part = take.folio.take(range(lo, hi))
        loc = Span(w["field"], lo, hi, part, w["probability"], w["next_probability"])
        assert loc.receipt() == w
        reopen(a.joint, z["title"], part)
        _, carrier = a.joint.transfer(part)
        assert same_json(carrier, log["carrier"])
        literal, method = reading(a.joint, loc, take)
        assert (literal, method) == (log["raw"], log["reading"])
    assert literal == z["literal"]
    doc = a.model.shelf.lookup(literal) if literal is not None else None
    assert z["entry"] == (h(doc.text()) if doc else None)
    assert z["found"] == (doc.head if doc else None)
    return literal, method, doc


def reply(a, q, doc, log):
    pics = portfolio(doc) if doc else ()
    ids = []
    bank = []
    for p, f in zip(pics, log["illustrations"], strict=True):
        g = image(a.model.shelf, p)
        assert (p["stage"], p["sha"], p["source"], g.digest) == (
            f["stage"],
            f["sha"],
            f["source"],
            f["image"],
        )
        ids.append(next((i for i, b in enumerate(bank) if same_raster(b, g)), len(bank)))
        if ids[-1] == len(bank):
            bank.append(g)
    material = Line(tuple(ids[t] if isinstance(t, int) else t for t in entry(doc, pics).pieces))
    fo = material.render(a.joint.alphabet.spelling, lambda i: bank[i])
    assert fo.fingerprint == log["answer"]["source"]
    reopen(a.joint, log["page"], fo)
    b = bind_page(a.model.codec.encode, camera_pieces(q)[0], material)
    return replay(a.joint, b, Folio(tuple(bank)), log["answer"], log["visual"], ANSWERS)


def assess(a, obs, req, row, tag, gold):
    t = obs["tag"]
    q = intake(a, t, req)
    assert same_json(obs["source"], capture(q))
    raw = [q.query.folio] + ([q.seen.folio] if q.question else [])
    for c, p in zip(obs["streams"], raw, strict=True):
        reopen(a.joint, c, p)
    route = t["route"]
    expected = row[{"last": "donor", "english": "english"}.get(route, "head")]
    original = a.model.shelf.lookup(expected)
    assert original and original.head == expected
    if route != "last":
        assert original.group == t["group"]
    output = {}
    for k, z in obs["results"].items():
        key, m, doc = consult(a, k, q, z)
        d = dict(title=key == expected, entry=bool(doc and doc.head == expected))
        reused = z.get("reuse")
        seconds = 0
        if route in FULL:
            y = obs["results"][reused] if reused else z
            r = reply(a, q, doc, y["reply"])
            new = earned(key, doc, r, *gold, a.joint.alphabet.words)
            assert all(new[n] == v for n, v in d.items())
            d = {n: bool(new[n]) for n in METRICS}
            seconds = y["seconds"]
        output[k] = dict(scores=d, reading=m, consult=z["time"], reused=reused, write=seconds)
    return dict(
        i=t["ordinal"],
        group=t["group"],
        route=route,
        language=tag["language"],
        reverse=tag["reverse"],
        camera=obs["camera"],
        arms=output,
    )


def comparison(x):
    a = np.asarray(x, dtype=np.float64)
    assert a.ndim == 2 and a.shape[1] > 0 and a.shape[0] == len(ARMS)
    n = a.shape[1]
    counts = {k: int(v.sum()) for k, v in zip(ARMS, a, strict=True)}
    index = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(10000, n))
    deltas = {}
    for i, j in ((1, 0), (2, 0), (1, 2)):
        d = a[i] - a[j]
        deltas[ARMS[i] + "-" + ARMS[j]] = dict(
            gain=int((d > 0).sum()),
            loss=int((d < 0).sum()),
            diff=float(d.mean()),
            interval=np.percentile(d[index].mean(1), [2.5, 97.5]).tolist(),
        )
    return dict(n=n, hits=counts, paired=deltas)


def metrics(rows):
    assert len(rows) and len(set(z["group"] for z in rows)) == len(rows)
    keys = tuple(rows[0]["arms"][ARMS[0]]["scores"])
    return {k: comparison([[v["arms"][arm]["scores"][k] for v in rows] for arm in ARMS]) for k in keys}


def summarize(scores, choice):
    gr = defaultdict(list)
    for r in scores:
        gr[r["route"]].append(r)
    assert list(gr) == list(VIEWS) and len(scores) == 640
    double = []
    for x, y in zip(gr["first"], gr["last"], strict=True):
        assert x["group"] == y["group"] and x["i"] == y["i"]
        double.append(
            dict(
                x,
                arms={
                    k: dict(
                        scores={
                            m: x["arms"][k]["scores"][m] and y["arms"][k]["scores"][m]
                            for m in ("title", "entry")
                        }
                    )
                    for k in ARMS
                },
            )
        )
    gr["both"] = double
    results = {}
    for route, seq in gr.items():
        assert len(seq) == 128 and all(r["i"] == i for i, r in enumerate(seq))
        sets = dict(
            all=seq,
            en=[r for r in seq if r["language"] == "en"],
            zh=[r for r in seq if r["language"] == "zh"],
        )
        if route in FULL:
            sets.update(
                forward=[r for r in seq if not r["reverse"]], reverse=[r for r in seq if r["reverse"]]
            )
        results[route] = {name: metrics(c) for name, c in sets.items()}

    def low(route, key, compare=choice + "-spell"):
        return results[route]["all"][key]["paired"][compare]["interval"][0]

    checks = dict(
        title=low("direct", "title") > 0,
        main=low("direct", "main") > 0,
        grounding=low("direct", "grounded") > -0.05,
        drawing=low("drawing", "main") > -0.05,
        english=low("english", "title") > -0.05,
        majority=results["direct"]["all"]["main"]["hits"][choice] > 64,
    )
    final = dict(
        checks=checks, eligible=all(checks.values()), ink_advantage=low("direct", "main", "ink-code") > 0
    )
    cost = dict(camera=sum(z["camera"] for z in scores))
    for k in ARMS:
        v = [z["arms"][k] for z in scores]
        t = [z["consult"] for z in v]
        cost[k] = dict(
            consult=sum(t),
            median=float(np.median(t)),
            composition=sum(z["write"] for z in v if not z["reused"]),
            reused=sum(bool(z["reused"]) for z in v),
            reading=dict(Counter(z["reading"] for z in v)),
        )
    return results, final, cost


@torch.inference_mode()
def main(pin):
    if RESULT.exists() or SCORES.exists():
        raise FileExistsError
    start = time.perf_counter()
    cg = cpu()
    f, req = close(pin)
    p = f["settings"]
    truth = key()
    raw = read(ROWS)
    orig = sealed(p["panel"])["cases"]
    a, _ = Model.load(DEPLOY, device="cpu", expected=p["legacy"]["parent"]["card"])
    data = []
    try:
        for i, (t, query) in enumerate(req):
            j = t["ordinal"]
            panel = orig[j]
            if i % len(VIEWS) == 0:
                gold = get_page(a, panel, raw[j], truth[j])
            obj = load(i, f["contract"], t)
            data.append(assess(a, obj, query, raw[j], panel, gold))
            if i == 0 or (i + 1) % 80 == 0:
                print(i + 1, round(time.perf_counter() - start, 1), flush=True)
    finally:
        a.close()
    results, decision, cost = summarize(data, p["selected"])
    assert pin == sha(FREEZE)
    write(
        RESULT,
        dict(
            freeze=pin,
            code=sha(__file__),
            private=save_rows(SCORES, data),
            selected=p["selected"],
            results=results,
            seed=SEED,
            decision=decision,
            seconds=cost,
            bill=receipt(cg, start),
        ),
    )
    print("result", sha(RESULT), decision, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
