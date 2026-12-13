"""Independent recount from raw actions, physical source order, and shifted rows."""

from collections import Counter, defaultdict
from hashlib import sha256
import struct
import sys
import time

import numpy as np

from radial.stream_codec import V, END
from radial.stream_local_words import prepare
from research import grade_stream_visual_match as score
from research import prepare_stream_visual_match as panel
from research import emit_stream_visual_match as run
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

RULES = ("original", "practice", "brush", "calibrated", "joint")
OUT = panel.PUB / "verification.json"


def cluster_ci(groups, rows):
    names = sorted(set(groups))
    scores = np.array(rows, int)
    index = {v: i for i, v in enumerate(names)}
    group = np.array([index[g] for g in groups])
    # Per-cluster totals and empirical multiplicities. No calls to the primary reducer.
    n = len(names)
    value = np.array([np.bincount(group, weights=scores[:, -1] - scores[:, j]) for j in range(4)])
    sizes = np.bincount(group)
    sampled = np.random.Generator(np.random.PCG64(841103)).integers(n, size=(10000, n))
    count = np.array([np.bincount(s, minlength=n) for s in sampled])
    return np.percentile((count @ value.T) / (count @ sizes)[:, None], [2.5, 97.5], axis=0).T


def exposure(doc):
    d = {r.address: r for r in panel.drawings(doc["prior"])}
    d.update({m.address: m for m in panel.held(doc["alphabets"])})
    ref = {
        k[0]: k[1]
        for k in sorted((r["address"], r) for r in load_rows(panel.SHAPES, doc["descriptions"]))
    }
    labels = defaultdict(set)
    seen = set()
    for t in load_rows(panel.TABLES, doc["tables"]):
        row = t["rows"]
        assert t["table"] == len(seen)
        seen.add(t["table"])
        assert len(row) == 8 and len({d[k].image for r in row for k in r}) == 24
        keys = {d[k].label for k, _, _ in row}
        assert len(keys) == 8
        for k, q, v in row:
            source = t["name"]
            a, b, c = d[k], d[q], d[v]
            assert (
                source == a.source == b.source == c.source and a.label == b.label and c.label not in keys
            )
            for z in (a, b, c):
                m = ref[z.address]
                assert (tuple(m["size"]), m["rgba"]) == z.image
            if source in ("clay", "stust") or (source in ("bei", "tie") and a.written and b.written):
                assert a.hand != b.hand
            if source == "history":
                assert a.comparison and b.comparison and a.comparison != b.comparison
        if t["cohort"] != "alphabet":
            assert not labels[source].intersection(keys)
        labels[source].update(keys)
    return dict(
        tables=len(seen), records=len(ref), titles={s: len(k) for s, k in sorted(labels.items())}
    )


def physical(group, expected, query, letters, order, joint):
    # Reconstruct every bound prompt via the real mixed glyph stream, including Equisymbol.
    row = run.compose(query)
    spelling = joint.alphabet.spelling

    def choose(a):
        return letters[order[a]]

    page = row.page.render(spelling, choose)
    user = row.user.render(spelling, choose)
    observed = prepare(joint, page, user)
    target = observed.bind(joint)
    assert list(target.prompt) == group["visual"] and not target.target
    assert observed.images.cells == tuple(letters[j] for j in group["objects"])
    assert len(page) > 16 and len(user) > 0
    assert target.objects == tuple(range(len(group["objects"])))
    assert expected in group["objects"]


def independently(locked, doc, key, ink, stats):
    tables = list(load_rows(panel.TABLES, doc["tables"]))
    questions = load_rows(panel.CASES, doc["prompts"])
    expected = load_rows(panel.GOLD, doc["key"])
    prompts = load_rows(run.REQUESTS, locked["requests"])
    inputs = [
        load_rows(run.file(run.NEW_SET, k), locked["outputs"][run.NEW_SET][k]["sha256"]) for k in RULES
    ]
    _, joint = run.previous.language()
    pictures, order = run.library(doc)
    hits = defaultdict(list)
    table_ids = defaultdict(list)
    whole = defaultdict(list)
    names = ["second", "shift", "rotate", "exact"]
    for i, (src, goal, page, *res) in enumerate(zip(questions, expected, prompts, *inputs, strict=True)):
        approved = next(key)
        t, rem = divmod(i, 32)
        k, how = divmod(rem, 4)
        chosen = tables[t]
        tag = chosen["cohort"]
        assert (
            goal["table"] == t
            and goal["row"] == k
            and goal["view"] == names[how]
            and goal["cohort"] == tag
        )
        lines = chosen["rows"]
        pairs = [[lines[j][0], lines[(j - int(how == 1)) % 8][2]] for j in range(8)]
        if how == 2:
            pairs = pairs[5:] + pairs[:5]
        assert src["pairs"] == pairs and src["query"] == lines[k][0 if how == 3 else 1]
        wanted = lines[(k - int(how == 1)) % 8][2]
        assert goal["expected"] == wanted
        pos = 2 * ((k + (3 if how == 2 else 0)) % 8) + 1
        expected_object = order[wanted]
        assert page["objects"][pos] == expected_object
        physical(page, expected_object, src, pictures, order, joint)
        glyph = pictures[expected_object]
        digest = sha256(
            b"folio/1" + sha256(struct.pack("<II", glyph.width, glyph.height) + glyph.rgba).digest()
        ).hexdigest()
        good = []
        for branch, r in zip(RULES, res, strict=True):
            ok = r["actions"] == [pos + V, END]
            g = approved["values"][branch]
            assert ok == g["success"] == (r["stop"] == "eos" and g["surface"] == digest)
            assert r["id"] == approved["id"] == src["id"] == goal["id"] == page["id"] == i
            good.append(int(ok))
            if ok:
                ink[branch] += glyph.width * glyph.height
        hits[tag].append(good)
        if not how:
            table_ids[tag].append(chosen["name"] if tag == "alphabet" else t)
        if (i + 1) % 2048 == 0:
            print("reconstructed", i + 1, flush=True)
    assert i + 1 == doc["cases"]
    for tag, h in hits.items():
        arr = np.asarray(h).reshape((-1, 4, len(RULES)))
        for j, measure in enumerate(names + ["all_three"]):
            values = arr[:, j] if j < 4 else arr[:, :3].prod(axis=1)
            assert stats[tag]["correct"][measure] == dict(zip(RULES, values.sum(0), strict=True))
        whole[tag] = arr[:, 0]
    return table_ids, whole


def retention(locked, h, key, groups, whole):
    manifest = read(run.previous.previous.RESULT)
    _, items = run.regression(h)
    relevant = {r["id"] for r in items}
    expected = {
        r["id"]: r
        for r in load_rows(run.previous.previous.ROWS, manifest["rows"])
        if r["id"] in relevant
    }
    saved = [
        load_rows(run.file(run.OLD_SET, k), locked["outputs"][run.OLD_SET][k]["sha256"]) for k in RULES
    ]
    for i, (req, *events) in enumerate(zip(items, *saved, strict=True)):
        r = expected[req["id"]]
        g = next(key)
        assert g["old"] == req["id"] and g["id"] == i and g["cluster"] == r["cluster"]
        row = []
        for arm, event in zip(RULES, events, strict=True):
            data = g["values"][arm]
            assert event["id"] == i
            ok = event["actions"][-1:] == [END] and data["surface"] == r["target"]
            assert ok == data["success"]
            row.append(int(ok))
        groups[run.OLD_SET].append(r["cluster"])
        whole[run.OLD_SET].append(row)
    assert not list(key) and i == 799


def main(result, release):
    root = panel.cpu()
    t = time.perf_counter()
    assert not OUT.exists() and sha(score.RESULT) == result and __debug__
    r = read(score.RESULT)
    assert r["freeze"] == release and r["code"] == sha(score.__file__)
    locked, h, doc = run.frozen(release)
    rows = load_rows(score.LEDGER, r["ledger"])
    statistics = exposure(doc)
    ink = Counter()
    groups, primary = independently(locked, doc, rows, ink, r["panels"])
    retention(locked, h, rows, groups, primary)
    worst = 0
    for tag, s in r["panels"].items():
        if tag == run.OLD_SET:
            assert dict(zip(RULES, np.asarray(primary[tag]).sum(0), strict=True)) == s["correct"]
        cal = cluster_ci(groups[tag], primary[tag])
        err = np.max(np.abs(cal - np.asarray([s["joint_minus"][k]["interval"] for k in RULES[:-1]])))
        worst = max(float(err), worst)
    assert worst < 1e-14 and time.perf_counter() - t < 3600
    write(
        OUT,
        dict(
            result=result,
            release=release,
            roster=statistics,
            max_ci_drift=worst,
            intervals=len(primary) * 4,
            reconstructed=doc["cases"],
            verified_images=ink,
            answers=(doc["cases"] + 800) * len(RULES),
            resources=panel.receipt(root, t),
            code=sha(__file__),
        ),
    )
    print(sha(OUT))


if __name__ == "__main__":
    main(*sys.argv[1:])
