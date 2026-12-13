"""Require the visible picture plus its natural stop in each instructed order."""

from __future__ import annotations
from collections import Counter, defaultdict
import math
import time
import sys
from functools import lru_cache

import numpy as np

from radial.stream_codec import V, END
from radial.stream_folio import Folio
from radial.stream_local_words import realize
from research import emit_stream_neighbor as run
from research.register_stream_neighbor import PUB, PRIVATE, KEY, STYLES, ROLES, TESTS, CHANGES, pictures
from research.stream_neighbor_sources import cpu, receipt, sha, read, write, save_rows, load_rows

SEED = 841502
RESULT = PUB / "result.json"
GRADES = PRIVATE / "grades.jsonl.gz"
GUIDED = ("key_original", "key_brush")
ALL = run.ARMS["page"] + GUIDED


def test(g, b, event, get, joint):
    """Rebuild the complete surface through both the action and visible channels."""
    output = {}
    target = g["target"]
    true = get(target).digest if target is not None else None
    if b is None:
        assert g["status"] != "available"
        return {k: dict(success=False, available=False, asked=False) for k in ALL}
    bank = Folio(tuple(get(n) for n in b.objects))
    assert target is None or target in b.objects
    for name, r in event["answers"].items():
        actions = tuple(r["actions"])
        z = realize(joint, bank, actions)
        assert z.stop == r["stop"] and z.actions == actions
        success = (
            z.stop == "eos"
            and len(z.addresses) == len(z.visual) == 1
            and z.visual.cells[0].digest == true
        )
        assert success == (target is not None and actions == (V + b.objects.index(target), END))
        chosen = b.objects[z.addresses[0]] if len(z.addresses) == len(z.visual) == 1 else None
        output[name] = dict(
            success=success,
            asked=True,
            available=true is not None,
            chosen=chosen,
            eos=z.stop == "eos",
            confidence=len(z.addresses) == len(z.visual) == 1
            and z.stop == "eos"
            and min(r["logps"]) > -math.log(2),
            surface=z.visual.fingerprint,
            field_changes=r["field"]["mode_changes"],
        )
    if g["mode"] == "page":
        page = [b.objects[b.prompt[j] - V] for j in b.positions[:-1]]
        for k, index in event["matches"].items():
            advance = index + ROLES.index(g["role"]) - 1
            chosen = page[advance] if 0 <= advance < len(page) else None
            output["key_" + k] = dict(
                success=target is not None and target == chosen,
                asked=True,
                available=true is not None,
                chosen=chosen,
            )
    return output


def rows(records, items, truth, joint):
    with pictures() as open_image:
        get = lru_cache(maxsize=2048)(open_image)
        for i, (entry, (tag, source), goal) in enumerate(zip(records, items, truth, strict=True)):
            assert entry["id"] == goal["id"] == i and entry["mode"] == goal["mode"] == tag
            grade = test(goal, source, entry, get, joint)
            assert tuple(grade) == (ALL if tag == "page" else run.ARMS[tag])
            yield dict(**goal, grades=grade)
            if (i + 1) % 2000 == 0:
                print("recovered", i + 1, flush=True)


def bucket(table):
    if not table:
        return dict(keys=0)
    result = {}
    methods = run.ARMS["table"]
    matrix = np.array([[r["grades"][k]["success"] for k in methods] for r in table], int).reshape(
        -1, 4, len(methods)
    )
    for i, kind in enumerate(CHANGES):
        assert all(row["phase"] == kind for row in table[i::4])
        result[kind] = dict(zip(methods, matrix[:, i].sum(0).tolist(), strict=True))
    result["all_three"] = dict(zip(methods, matrix[:, :3].prod(1).sum(0).tolist(), strict=True))
    return dict(tables=len(table) // 32, keys=len(matrix), answers=result)


def records(events):
    return {
        name: dict(
            n=len(events),
            correct=sum(r["grades"][name]["success"] for r in events),
            covered=sum(r["grades"][name]["available"] for r in events),
        )
        for name in ALL
    }


def statistics(groups):
    # Groups consist of the same before, self and after instructions and the same pages.
    n = len(groups)
    if not n:
        return dict(n=0)
    h = np.array([[[r["grades"][k]["success"] for k in ALL] for r in triple] for triple in groups], int)
    cover = np.asarray([[r["grades"]["frozen"]["available"] for r in triple] for triple in groups], int)
    assert h.shape == (n, 3, len(ALL)) and (h <= cover[:, :, None]).all()
    p = cover[:, ::2].prod(1)
    z = h[:, ::2].prod(1)

    def counts(x):
        return dict(zip(ALL, x.sum(0).tolist(), strict=True))

    marginal = {
        k: dict(covered=int(cover[:, j].sum()), correct=counts(h[:, j])) for j, k in enumerate(ROLES)
    }
    return dict(
        n=n,
        roles=marginal,
        cover_two=int(p.sum()),
        cover_all=int(cover.prod(1).sum()),
        both=counts(z),
        joint=counts(h.prod(1)),
        within_cover=counts(h[cover.prod(1) > 0].prod(1)),
    )


def contrast(x, draws):
    z = np.array(x, float)
    return dict(
        mean=float(z.mean()),
        by_book=z.tolist(),
        wins=int((z > 0).sum()),
        losses=int((z < 0).sum()),
        interval=np.quantile(z[draws].mean(1), [0.025, 0.975]).tolist(),
    )


def panel(triples):
    result = statistics(triples)
    books = defaultdict(list)
    for block in triples:
        assert tuple(r["role"] for r in block) == ROLES and len({r["pair"] for r in block}) == 1
        books[block[0]["group"]].append(block)
    by_book = [statistics(v) for _, v in sorted(books.items())]
    ratios = np.array([[r["both"][k] / r["n"] for k in ALL] for r in by_book])
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(len(books), size=(10000, len(books)))
    compared = {
        model + "_minus_" + base: contrast(
            ratios[:, ALL.index(model)] - ratios[:, ALL.index(base)], draws
        )
        for model in ("continue", "displace")
        for base in ALL
        if base != model
    }
    result.update(
        books=by_book,
        book_accuracy={k: contrast(x, draws) for k, x in zip(ALL, ratios.T, strict=True)},
        differences=compared,
    )
    splits = {
        "english": lambda r: r["language"] == 0,
        "chinese": lambda r: r["language"] == 1,
        "disjoint": lambda r: r["disjoint"],
        "outside": lambda r: r["key_oov"],
        "inside": lambda r: not r["key_oov"],
        "supplementary": lambda r: r["key_high"],
    }
    result["subsets"] = {
        name: statistics([x for x in triples if fn(x[0])]) for name, fn in splits.items()
    }
    flat = [r for block in triples for r in block]
    result["answers"] = {
        name: records([r for r in flat if r[name]])
        for name in ("unlisted", "supplementary", "opaque", "uncertain")
    }
    result["evidence"] = {}
    for name in run.ARMS["page"]:
        high = [r for r in flat if r["grades"][name].get("confidence")]
        result["evidence"][name] = dict(
            above_half_both_steps=len(high),
            correct=sum(r["grades"][name]["success"] for r in high),
            eos=sum(r["grades"][name].get("eos", False) for r in flat),
            acted=sum(r["grades"][name]["asked"] for r in flat),
            changes=sum(r["grades"][name].get("field_changes", 0) for r in flat),
        )
    result["cases"] = dict(Counter(r["status"] for r in flat))
    return result


def decision(panels):
    primary = panels["automatic"]["alternate"]
    f = primary["both"]
    n = primary["n"]
    comparisons = primary["differences"]
    flags = {}
    for k in ("continue", "displace"):
        flags[k] = (
            2 * f[k] >= n
            and comparisons[k + "_minus_frozen"]["wins"] >= 3
            and all(z["evidence"][k]["changes"] == 0 for q in panels.values() for z in q.values())
        )
    selected = (
        "displace"
        if flags["displace"] and f["displace"] >= f["continue"]
        else ("continue" if flags["continue"] else None)
    )
    contribution = (
        flags["displace"]
        and 100 * (f["displace"] - f["continue"]) >= 2 * n
        and comparisons["displace_minus_continue"]["wins"] >= 3
    )
    return dict(gates=flags, option=selected, contribution=contribution)


def verified(pin):
    if not __debug__ or sha(RESULT) != pin:
        raise ValueError("Verify result first")
    v = read(RESULT)
    assert (
        v["code"] == sha(__file__)
        and sha(GRADES) == v["records"]
        and v["decision"] == decision(v["page"])
    )
    return v


def main(pin):
    cg = cpu()
    start = time.perf_counter()
    assert not GRADES.exists() and not RESULT.exists()
    _, data, items, replies = run.frozen(pin)
    _, joint = run.train.corpus.language()
    events = list(rows(replies, items, load_rows(KEY, data["private"][KEY.name]), joint))
    aggregate = {}
    for layer in STYLES:
        aggregate[layer] = {}
        for kind in TESTS:
            z = [r for r in events if r["mode"] == "page" and r["cue"] == kind and r["layer"] == layer]
            assert len(z) == 3 * data["enrollment"]["selected"]
            entry = panel([z[i : i + 3] for i in range(0, len(z), 3)])
            print(layer, kind, entry["n"], entry["both"], flush=True)
            aggregate[layer][kind] = entry
    idx = bucket([r for r in events if r["mode"] == "table"])
    assert time.perf_counter() - start < 3600
    write(
        RESULT,
        dict(
            freeze=pin,
            code=sha(__file__),
            seed=SEED,
            draws=10000,
            page=aggregate,
            table=idx,
            decision=decision(aggregate),
            records=save_rows(GRADES, events),
            cost=receipt(cg, start),
        ),
    )
    print(sha(RESULT), verified(sha(RESULT))["decision"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
