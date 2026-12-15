"""Recount the anonymous two-pointer answers only after both runs are closed."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict
from io import BytesIO
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from radial import form_order as law
from radial.stream_folio import Glyph
from radial.stream_shelf import file_hash
from research import (
    emit_form_selector as emit,
    form_catalogues as cat,
    chronicle_sources as src,
    chronicle_requests as roster,
)

LEDGER = roster.PUBLIC / "address_scores.jsonl.gz"
PRIVATE = roster.HERE / "individual.jsonl.gz"
RESULT = roster.PUBLIC / "result.json"
PREVIOUS = roster.SOURCE / "scores.jsonl.gz"
COMPARATOR = "18d54e5d0cb231a9d333a816d2a43b828a7d53d997e456378660df13b18a7c8b"
ARMS = ("joint", "local", "independent", "constrained", "fixed")
PAIRED = {
    "joint": ("joint", "legal"),
    "local": ("joint", "greedy"),
    "independent": ("independent", "greedy"),
    "constrained": ("independent", "legal"),
}
COUNTS = (
    "position",
    "heading",
    "same_ink",
    "stop",
    "order",
    "delivery",
    "whole",
    "diagnostic",
    "rejected",
    "empty",
    "fast",
    "drawings",
)
BASE = "joint"
LANG = ("en", "zh")


def parse(path):
    with gzip.open(path) as f:
        for row in f:
            yield json.loads(row)


def older():
    roster.assert_hash(PREVIOUS, COMPARATOR)
    hits = {}
    for x in parse(PREVIOUS):
        if x["view"] in ("typed", "direct"):
            grade = x["scores"]["pointer"]
            hits[x["id"], x["view"]] = int(
                grade["name"] and grade["ended"] and grade["two"] and grade["first"] and grade["second"]
            )
    assert len(hits) == 192
    return hits


def reading(key):
    return np.frombuffer(bytes.fromhex(key), dtype="<f4")


def choices(values):
    # Separate log normalization and exhaustive scoring by direct summation.
    p = reading(values).astype(np.float64).reshape(7, 7)
    lp = p - np.logaddexp.reduce(p, axis=1)[:, None]
    scores = np.zeros(1957)
    for j, (ii, kk) in enumerate(law.IDX):
        scores[ii] += lp[j, kk]
    winner = int(scores.argmax())
    tie = int(np.sum(scores == scores[winner]))
    plan = law.PLANS[winner]
    if np.sum(scores >= scores[winner] - 1e-11) > 1:
        # Use the specified shifted sum on near ties. Exact equality follows
        # the shortest, lexicographically earliest canonical sequence.
        direct, _ = law.exhaustive(law.log_probs(p))
        assert abs(scores[law.RANK[direct.plan]] - scores[winner]) < 1e-10
        plan = direct.plan
    arg = list(map(int, p.argmax(-1)))
    terminated = 6 in arg
    local = tuple(arg[: arg.index(6)] if terminated else arg)
    return {"legal": (plan, True), "greedy": (local, terminated)}, tie


def verify_tiles():
    digests = src.unpack(emit.OUT / "digests.json")
    with ZipFile(emit.OUT / "returned.zip") as z:
        assert len(z.infolist()) == len(set(z.namelist())) == len(digests)
        for key, stamp in digests.items():
            image = z.read(key + ".png")
            if src.sha(image) != stamp or Glyph.from_image(Image.open(BytesIO(image))).digest != key:
                raise ValueError("Damaged delivered glyph")
    return set(digests)


def responses(obs):
    return dict(fixed=obs["fixed"], **{name: obs[w][d] for name, (w, d) in PAIRED.items()})


def replay(board, tiles, obs, privileged):
    canon = law.orient(board.keys)
    direct = {}
    projections = {}
    ties = {}
    for mode in ("independent", "joint"):
        record = obs[mode]
        p = reading(record["pointer"])
        assert np.isfinite(p).all() and len(p) == len(tiles)
        position = int(p.argmax())
        index = board.directory.find(tiles[position])
        methods, n = choices(record["logits"])
        ties[mode] = [int(np.sum(p == p.max())), n]
        for name, (learned, decoder) in PAIRED.items():
            if learned != mode:
                continue
            plan, stop = methods[decoder]
            direct[name] = (position, index, [canon[k] for k in plan], stop)
        if privileged:
            methods, _ = choices(privileged[mode])
            for name, (learned, decoder) in PAIRED.items():
                if learned == mode:
                    plan, stop = methods[decoder]
                    projections[name] = ([canon[k] for k in plan], stop)
    first, row = board.directory.first(tiles)
    order = cat.presentation(obs)
    fixed = [order.index(i) for i in range(6) if board.at(row)[order.index(i)] is not None]
    direct["fixed"] = (first if first is not None else 0, row, fixed, True)
    assert set(direct) == set(ARMS)
    for name, r in responses(obs).items():
        assert (r["position"], r["page"], r["slots"], r["stop"]) == direct[name]
    return projections, ties


def verify_material(r, board, query, books, keys, digests):
    j = r["position"]
    place = r["page"]
    addresses = r["slots"] if place is not None else []
    returned = [board.at(place)[i] for i in addresses]
    assert returned == r["returned"]
    delivered = [query.cells[j].digest]
    payloads = []
    for i, p in zip(addresses, returned, strict=True):
        delivered.append(keys[i])
        if p is not None:
            physical = books.images.cell(p).digest
            delivered.append(physical)
            payloads.append(physical)
        else:
            payloads.append(None)
    assert delivered == r["cells"] and set(delivered) <= digests
    return payloads


def grade_one(v, board, books, obs, reference, diagnostic, digests, hits, raw):
    tiles, query = cat.pictured(v, obs["face"], obs["view"])
    assert obs["question"] == query.fingerprint
    if diagnostic:
        assert obs["id"] == diagnostic["id"]
    if obs["view"] == "payload":
        row, j, u, p = books.change(v)
        assert obs["donor"] == [row, j, u, p]
        assert row != u and board.rows[u][j] == p != board.rows[row][j]
        board = board.replace(row, j, p)
    else:
        assert obs["donor"] is None
    projection, ties = replay(board, tiles, obs, diagnostic)
    order = cat.presentation(obs)
    wanted = [order.index(k) for k in v["request"]]
    head = books.teacher(v)
    target = [board.at(head)[k] for k in wanted]
    if v["split"] in cat.OLD:
        requirements = v["targets"]
        archive = hits[v["original"], "typed" if v["split"] == "legacy" else "direct"]
    else:
        requirements = [books.images.cell(t).digest if t else None for t in target]
        archive = None
    glyphs = [cat.title(k).digest for k in board.keys]
    result = {}
    rotated = obs["view"] == "rotate"
    interventions = {}
    for name, r in responses(obs).items():
        actual = verify_material(r, board, query, books, glyphs, digests)
        same = r["position"] == v["at"]
        matching = r["page"] is not None and r["page"] == head
        exact_order = bool(r["slots"] == wanted and r["stop"])
        output = bool(actual == requirements and r["page"] is not None)
        diag = projection[name] == (wanted, True) if name in projection else None
        if name == "fixed" and diagnostic:
            diag = [j for j in range(6) if board.at(head)[j] is not None] == wanted
        ok = same and matching and exact_order and output
        result[name] = dict(
            position=same,
            heading=matching,
            same_ink=tiles[r["position"]] == tiles[v["at"]],
            stop=r["stop"],
            order=exact_order,
            delivery=output,
            whole=bool(ok),
            diagnostic=diag,
            rejected=r["page"] is None,
            empty=any(x is None for x in r["returned"]),
            fast=r["shortcut"],
            drawings=sum(x is not None for x in actual),
        )
        if obs["view"] in ("rotate", "payload"):
            prev = responses(reference)[name]
            same_route = all(prev[t] == r[t] for t in ("position", "page", "stop")) and prev[
                "slots"
            ] == [order[j] for j in r["slots"]]
            if rotated:
                interventions[name] = dict(
                    stable=same_route,
                    bytes=r["cells"] == prev["cells"],
                    moved=r["slots"] != prev["slots"],
                )
            else:
                row, j, u, p = obs["donor"]
                served = prev["page"] == row and j in prev["slots"]
                expected = [
                    p if k == j and prev["page"] == row else image
                    for k, image in zip(prev["slots"], prev["returned"])
                ]
                interventions[name] = dict(
                    stable=same_route,
                    served=served,
                    changed=r["cells"] != prev["cells"],
                    followed=served and r["returned"] == expected and same_route,
                )
                assert (r["cells"] != prev["cells"]) == served
                assert r["returned"] == expected
    if reference:
        assert obs["question"] == reference["question"]
        for mode in ("joint", "independent"):
            for field in ("pointer", "logits"):
                a = reading(obs[mode][field])
                b = reading(reference[mode][field])
                raw[mode + "_" + field] = max(raw[mode + "_" + field], float(abs(a - b).max()))
    return dict(
        id=v["id"],
        rank=v["rank"],
        split=v["split"],
        lang=v["lang"],
        kind=v["kind"],
        template=v["template"],
        face=obs["face"],
        view=obs["view"],
        arms=result,
        old=archive,
        interventions=interventions,
        ties=ties,
        family=v["original"] if v["split"] in cat.OLD else v["rank"],
        base=v.get("original"),
    )


def recount(books, inputs):
    digests = verify_tiles()
    hits = older()
    raw = defaultdict(float)
    original = {}
    total = 0
    review = iter(parse(emit.OUT / "diagnostic.jsonl.gz"))
    standard = iter(parse(emit.OUT / "responses.jsonl.gz"))
    for face, view, old, cases in cat.groups(books, inputs):
        board = books.page(old, face, view)
        for v in cases:
            stamp = next(standard)
            assert stamp["id"] == cat.identifier(face, view, v)
            designation = (face, v["id"])
            if v["split"] == "page" and view == "original":
                original[designation] = stamp
            prev = original[designation] if view in ("payload", "rotate") else None
            oracle = next(review) if view == "original" else None
            total += 1
            yield grade_one(v, board, books, stamp, prev, oracle, digests, hits, raw)
        print(face, view, old, total, flush=True)
    assert next(standard, None) is None and next(review, None) is None
    yield dict(raw)


def summarize(rows):
    out = {}
    for name in ARMS:
        a = [x["arms"][name] for x in rows]
        z = {k: sum(int(x[k]) for x in a if x[k] is not None) for k in COUNTS}
        z["ties"] = sum(x["ties"][PAIRED[name][0]][1] > 1 for x in rows) if name in PAIRED else None
        z["head_ties"] = sum(x["ties"][PAIRED[name][0]][0] > 1 for x in rows) if name in PAIRED else None
        z["same_ink_wrong_cell"] = sum(x["same_ink"] and not x["position"] for x in a)
        out[name] = z
    return dict(
        n=len(rows),
        families=len({x["family"] for x in rows}),
        arms=out,
        archive=sum(x["old"] or 0 for x in rows),
    )


def parts(rows, key):
    result = defaultdict(list)
    for x in rows:
        result[key(x)].append(x)
    return result


def macros(rows, older=False):
    fam = parts(rows, lambda x: x["family"])
    columns = (*ARMS, "earlier") if older else ARMS

    def vector(group):
        return np.array(
            [
                np.mean([x["old"] if k == "earlier" else x["arms"][k]["whole"] for x in group])
                for k in columns
            ]
        )

    matrix = np.stack([vector(fam[f]) for f in sorted(fam)])
    rng = np.random.default_rng(813472)
    trials = []
    for _ in range(100):
        ix = rng.integers(0, len(matrix), (100, len(matrix)))
        trials.append(matrix[ix].mean(1))
    samples = np.concatenate(trials)
    current = matrix.mean(0)
    return dict(
        n=len(rows),
        families=len(matrix),
        rates=dict(zip(columns, current.tolist())),
        joint_minus={
            k: dict(
                delta=float(current[0] - current[i]),
                ci=np.quantile(samples[:, 0] - samples[:, i], [0.025, 0.975]).tolist(),
            )
            for i, k in enumerate(columns)
            if i
        },
    )


def combined(q, a):
    return {
        n: sum(int(x["arms"][n]["whole"] and a[x["id"]]["arms"][n]["whole"]) for x in q) for n in ARMS
    }


def summary(records):
    batches = parts(records, lambda x: "/".join([x["split"], x["face"], x["view"]]))
    out = {}
    for k, r in batches.items():
        s = summarize(r)
        d = {}
        for lang, items in parts(r, lambda x: x["lang"]).items():
            a = summarize(items)
            if k.endswith("/original"):
                a["family"] = macros(items, r[0]["split"] in cat.OLD)
                a["by_kind"] = {
                    kind: summarize(q) for kind, q in parts(items, lambda x: x["kind"]).items()
                }
            if r[0]["split"] == "page" and lang in LANG and k.endswith("/original"):
                pairs = [x for x in items if x["kind"] == "pair"]
                rev = {x["id"].replace("-reverse", "-pair"): x for x in items if x["kind"] == "reverse"}
                a["both_orders"] = combined(pairs, rev)
                if k == "page/serif/original":
                    q = batches["switch/serif/original"]
                    a["both_subjects"] = combined(items, {x["base"]: x for x in q})
                    a["both_axes"] = combined(
                        [
                            x
                            for x in pairs
                            if x["arms"][BASE]["whole"] and rev[x["id"]]["arms"][BASE]["whole"]
                        ],
                        {x["base"]: x for x in q},
                    )[BASE]
                    switch = {x["base"]: x for x in q}
                    a["four_way"] = {
                        n: sum(
                            x["arms"][n]["whole"]
                            and rev[x["id"]]["arms"][n]["whole"]
                            and switch[x["id"]]["arms"][n]["whole"]
                            and switch[rev[x["id"]]["id"]]["arms"][n]["whole"]
                            for x in pairs
                        )
                        for n in ARMS
                    }
                    a["forms"] = {
                        name: {n: sum(x["arms"][n]["whole"] for x in u) for n in ARMS} | dict(n=len(u))
                        for name, u in parts(
                            items, lambda x: x["kind"] + "-" + str(x["template"])
                        ).items()
                    }
            d[lang] = a
        s["language"] = d
        if r[0]["split"] in cat.OLD:
            s["family"] = macros(r, True)
        if r[0]["interventions"]:
            s["edits"] = {
                name: dict(sum((Counter(v["interventions"][name]) for v in r), Counter()))
                for name in ARMS
            }
        out[k] = s
    return out


def decision(out):
    p = out["page/serif/original"]["language"]
    blank = out["absent/serif/original"]
    both = all(
        p[k]["family"]["rates"][BASE] > 0.8 and p[k]["family"]["joint_minus"]["fixed"]["ci"][0] > 0
        for k in LANG
    )
    missing = blank["n"] - blank["arms"][BASE]["rejected"]
    no_false = missing / blank["n"] <= 0.05
    legal = all(p[k]["family"]["joint_minus"]["independent"]["ci"][0] > 0 for k in LANG)
    old = out["legacy/serif/original"]["family"]["joint_minus"]["earlier"]["ci"][0] > -0.03
    return dict(
        primary=both and no_false,
        whole_and_fixed=both,
        missing_pass=no_false,
        served_absent=missing,
        absent_n=blank["n"],
        joint_gain=legal,
        retain_legacy=old,
    )


def run(pin):
    t = perf_counter()
    if not __debug__ or RESULT.exists() or LEDGER.exists() or PRIVATE.exists():
        raise ValueError("Require fresh grade")
    release = emit.close(pin)
    train = emit.fit.data.inputs(release["bindings"][str(emit.fit.data.SEAL)])
    meta = roster.held(train["reservation"])
    books = cat.Books(meta)
    queries = src.unpack(roster.PRIVATE)
    rows = list(recount(books, queries))
    raw = rows.pop()
    assert len(rows) == release["n"]
    with gzip.GzipFile(str(LEDGER), "xb", mtime=0) as pub, gzip.GzipFile(
        str(PRIVATE), "xb", mtime=0
    ) as priv:
        for row in rows:
            emit.pack(priv, row)
            if row["split"] not in cat.OLD:
                emit.pack(pub, row)
    report = summary(rows)
    verdict = decision(report)
    info = dict(
        freeze=pin,
        source=train["reservation"],
        script=file_hash(Path(__file__)),
        earlier=COMPARATOR,
        public=file_hash(LEDGER),
        private=file_hash(PRIVATE),
        n=len(rows),
        maximum_difference=dict(raw),
        report=report,
        decision=verdict,
        seconds=perf_counter() - t,
    )
    src.save(RESULT, info)
    print("checked", file_hash(RESULT), verdict, info["seconds"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
