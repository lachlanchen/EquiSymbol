"""Independent comparison using the delivered RGBA pages and a bit-vector edit DP."""

import base64
from collections import Counter, defaultdict
import math
import sys
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import study as o, origin
from .study import c


def marks(buf):
    assert len(buf) % 128 == 0
    return tuple(buf[i : i + 128] for i in range(0, len(buf), 128))


def readbuf(value):
    return marks(base64.b64decode(value, validate=True))


def key(symbols):
    return c.digest(b"".join(symbols))


def similarity(query, page):
    """Myers bit vector. Each bit is an entire 1024-pixel mark."""
    if not query:
        return float(not page)
    behind = -1
    ahead = 0
    target = len(query)
    head = 1 << (target - 1)
    d = target
    masks = defaultdict(int)
    for i, mark in enumerate(query):
        masks[mark] |= 1 << i
    for y in page:
        mask = masks.get(y, 0)
        vertical = mask | ahead
        same = (((mask & behind) + behind) ^ behind) | mask
        north = ahead | ~(same | behind)
        south = behind & same
        d += int(bool(north & head)) - int(bool(south & head))
        north = (north << 1) | 1
        south <<= 1
        behind = south | ~(north | vertical)
        ahead = north & vertical
    return 1 - d / max(target, len(page))


def display(z, row):
    raw = {}
    for ext in ("png", "eqg"):
        h = row[ext]
        v = z.read(h + "." + ext)
        assert c.digest(v) == h
        raw[ext] = v
    restored = Carrier.receive(lexicon(), raw["eqg"])
    assert restored.corrections == 0
    with Image.open(BytesIO(raw["png"])) as page:
        arr = np.asarray(page)
        assert page.mode == "RGBA"
    parts = []
    for rect, g in zip(row["boxes"], restored.ink.cells, strict=True):
        lft, up, rgt, bot = rect
        block = arr[up:bot, lft:rgt]
        assert min(lft, up) >= 0 and block.shape == (32, 32, 4)
        assert block.tobytes() == g.rgba and np.all(block[:, :, 3] == 255)
        t = np.packbits(block[:, :, 0] == 0, axis=None, bitorder="big")
        bits = np.unpackbits(t).reshape(32, 32)
        assert np.all((bits[:, :, None] * 255 + block[:, :, :3].astype(int)) == 255)
        parts.append(t.tobytes())
    assert key(parts) == row["display"]
    return tuple(parts)


def in_run(y, x):
    if len(y) == 0:
        return False
    return any(mark == y[0] and x[i : i + len(y)] == y for i, mark in enumerate(x))


def scoring(out, answer, refs, p, q, table, rec):
    a, b = map(lambda src: in_run(out, src), (p, q))
    seen = set(p) | set(q)
    made = [v for v in out if v not in seen]
    absent = [v for v in answer if v not in seen]
    end = rec["stop"] in ("eos", "interval", "boundary")
    steps = [t[1] for t in rec.get("trace", ())[:-1]]
    return dict(
        exact=int(out == answer and end),
        first=int(out[:1] == answer[:1]),
        first4=int(out[:4] == answer[:4]),
        any=int(end and out in refs),
        edit=similarity(answer, out),
        best_edit=max(similarity(ref, out) for ref in refs),
        stop=int(end),
        length=len(out),
        cells=len(answer),
        input_cells=len(out) - len(made),
        outside_bank=sum(t not in table for t in out),
        from_p=int(a),
        from_q=int(b),
        from_either=int(a or b),
        new_cells=len(made),
        new_hit=sum(min(made.count(t), absent.count(t)) for t in set(made)),
        new_needed=len(absent),
        missing_bank=sum(t not in table for t in answer),
        unreachable=int(any(x not in table and x not in seen for x in answer)),
        draw=steps.count(0),
        jump=steps.count(1),
        follow=steps.count(2),
        ink=key(out),
    )


def training(roster):
    v = np.load(o.file(roster, "values.npy"), allow_pickle=False)
    rows = np.load(o.file(roster, "rows.npy"), allow_pickle=False)
    table = np.load(o.file(roster, "tiles.npy"), allow_pickle=False)
    values = set(map(bytes, table))
    assert len(values) == len(table)
    rendered = set()
    for base, p, q, y, _, _ in rows:
        first = base + p + q
        ids = v[first : first + y]
        assert len(ids) == y and ids.min() > 0
        rendered.add(c.digest(table[ids - 1].tobytes()))
    return rendered, values


def inside(rows, summ):
    assert set(rows[0]["arms"]) == set(summ)
    for a in summ:
        for field, value in summ[a].items():
            actual = math.fsum(r["arms"][a][field] for r in rows)
            if field in ("edit", "best_edit"):
                actual /= len(rows)
            assert math.isclose(actual, value, abs_tol=2e-12, rel_tol=0), (
                field,
                value,
                actual,
            )


def resample(rows, item, seed=512058, expected_count=60):
    count = len(rows)
    assert count == item["n"]
    inside(rows, item["summary"])
    for axis in ("clean", "category", "group"):
        names = sorted(set(row[axis] for row in rows))
        for val in names:
            group = [row for row in rows if row[axis] == val]
            ref = item["groups"][axis + "/" + str(val)]
            assert ref["n"] == len(group)
            inside(group, ref["summary"])
    idx = np.random.Generator(np.random.PCG64(seed)).integers(0, count, (10000, count))
    n = 0
    drift = 0.0
    for pair, metrics in item["paired"].items():
        a, b = pair.split("_", 1)
        for f, rec in metrics.items():
            delta = np.array([r["arms"][a][f] - r["arms"][b][f] for r in rows], float)
            draws = np.sort(delta[idx].mean(axis=1))
            expected = [
                draws[249] * 0.025 + draws[250] * 0.975,
                draws[9749] * 0.975 + draws[9750] * 0.025,
            ]
            err = np.max(
                np.abs(
                    np.array([delta.mean(), *expected])
                    - [rec["estimate"], *rec["interval"]]
                )
            )
            assert err < 1e-11
            drift = max(drift, float(err))
            assert (
                rec["wins"] == (delta > 0).sum()
                and rec["losses"] == (delta < 0).sum()
                and rec["ties"] == (delta == 0).sum()
            )
            n += 1
    assert n == expected_count
    return n, drift


def main(pin):
    t, bound = o.begin(
        "recount",
        o.R / "recount.py",
        o.R / "origin.py",
        origin.FONT,
        o.path("result"),
        o.path("seal"),
    )
    result = o.read("result", pin)
    seal = o.read("seal", result["seal"])
    release = o.read("write", seal["write"])
    roster = o.read("roster", release["roster"])
    originals = {}
    for row in o.content(roster, "sources.gz"):
        p, q = readbuf(row["p"]), readbuf(row["q"])
        assert key(p) == row["ph"] and key(q) == row["qh"]
        originals[row["panel"], row["i"]] = (p, q)
    visible = {}
    with ZipFile(o.file(seal, "ink.zip")) as stream:
        for record in o.content(seal, "packets.gz"):
            visible[record["display"]] = display(stream, record)
    assert len(visible) == seal["distinct"]
    authored, table = training(roster)
    labels = defaultdict(dict)
    stops = {origin.bitmap(t) for t in "。！？!?；;"}
    for r in o.content(release, "decisions.gz"):
        x = r["input"]
        group = x["panel"]
        i = x["i"]
        access = [i, i]
        n = roster["panels"][group]
        mode = x["mode"]
        if mode != "normal":
            j = ("other_p", "other_q").index(mode)
            for move in range(1, n):
                donor = (i + move) % n
                if originals[group, donor][j] != originals[group, i][j]:
                    access[j] = donor
                    break
        p, q = (originals[group, src][field] for field, src in enumerate(access))
        assert [x["p"], x["q"]] == access and key(p) == x["ph"] and key(q) == x["qh"]
        for arm, entry in r["arms"].items():
            out = visible[entry["display"]]
            if arm == "lead":
                assert (
                    out
                    == p[
                        : min(
                            [k + 1 for k, g in enumerate(p) if g in stops] or [len(p)]
                        )
                    ]
                )
            if arm == "quotation":
                assert out == p[slice(*entry["span"])]
            who = arm + ("/" + mode if mode != "normal" else "")
            assert who not in labels[group, i]
            labels[group, i][who] = (out, p, q, entry)
    assert len(labels) == result["rows"] == len(originals)
    assert sum(map(len, labels.values())) == release["outputs"] == seal["outputs"]
    # File and decision identities have now been reproduced on both panels.
    printed = defaultdict(list)
    checks = defaultdict(Counter)
    combos = defaultdict(lambda: defaultdict(Counter))
    for label, record in zip(
        o.content(roster, "targets.gz"), o.content(result, "scores.gz"), strict=True
    ):
        panel = label["panel"]
        i = label["i"]
        p, q = originals[panel, i]
        y = readbuf(label["canonical"])
        refs = [readbuf(a) for a in label["alternatives"]]
        category = (
            "span"
            if in_run(y, p) or in_run(y, q)
            else "dispersed"
            if set(y) <= set(p + q)
            else "new"
        )
        assert (panel, i, category, key(y), label["group"]) == (
            record["panel"],
            record["i"],
            record["category"],
            record["target"],
            record["group"],
        )
        assert [key(v) for v in refs] == record["alternatives"]
        target_novel = key(y) not in authored
        checks[panel]["novel_target"] += int(target_novel)
        for arm, (out, pp, qq, rec) in labels.pop((panel, i)).items():
            grade = scoring(out, y, refs, pp, qq, table, rec)
            assert grade == record["arms"][arm], arm
            novel = grade["ink"] not in authored
            hit = grade["exact"]
            wholly = grade["from_either"]
            combos[panel][arm].update(
                novel=int(novel),
                novel_exact=int(novel and hit),
                novel_any=int(novel and grade["any"]),
                novel_exact_dispersed=int(novel and hit and category == "dispersed"),
                novel_exact_new=int(novel and hit and category == "new"),
                other_than_run=int(bool(out) and not wholly),
                novel_other_than_run=int(bool(out) and not wholly and novel),
                outside_both_exact=int(grade["new_cells"] > 0 and hit),
            )
            checks[panel]["outputs"] += 1
        printed[panel].append(record)
    assert not labels
    intervals = {
        panel: resample(items, result["panels"][panel])
        for panel, items in printed.items()
    }
    assert result["panels"]["historic"]["summary"]["lead"]["exact"] == 66
    print(intervals, checks, flush=True)
    o.publish(
        "recount",
        t,
        bound,
        result=pin,
        distinct_fit_answers=len(authored),
        totals=checks,
        intervals=intervals,
        whole_response_novelty=combos,
        distinct_files=len(visible),
        matched=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
