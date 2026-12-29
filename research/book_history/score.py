"""One vote per printed query. The joint role test clusters all eight directions of a pair."""

from collections import Counter
import sys
import numpy as np

from . import emit, generic, directory, study as h, turns
from .study import c

FILE = "grades.gz"
LETTERS = ("zh", "en")
PRINTS = ("standard", "camera")


def references(review):
    checked = h.read("review", review)
    pages = h.read("pages", checked["pages"])["cases"]
    rows = c.read(h.file(checked, "reviewed.json"))
    questions = list(c.consume(h.W / "test.gz", checked["files"]["test.gz"]))
    grid = []
    for i, (page, row) in enumerate(zip(pages, rows, strict=True)):
        assert page["ordinal"] == row["ordinal"] == i and page["png"] == row["png"]
        grid.append(page | row)
    assert questions == list(turns.schedule(grid))
    return grid, questions


def intersection(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    t = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = w * t
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union


def measurable(idx, key, ref):
    entry = idx.by_id[key]
    found = entry["record"]["items"]
    ref_boxes = ref["boxes"]
    matches = [intersection(u["box"], v) for u, v in zip(found, ref_boxes)]
    enough = len(found) == len(ref_boxes) > 0 and all(x >= 0.5 for x in matches)
    labels = [a["label"] for a in found]
    return dict(
        status=entry["record"]["status"],
        count=len(found),
        geometry=enough,
        iou=matches,
        captions=enough and labels == ref["labels"],
        expected=len(ref_boxes),
        caption_cells=sum(
            s >= 0.5 and a == b for s, a, b in zip(matches, labels, ref["labels"])
        ),
    )


def analyse(record, tally, targets, plans, lib, base):
    packets = c.read(h.file(record, "packets.json"))
    chosen = list(c.consume(h.W / emit.LEDGER, record["files"][emit.LEDGER]))
    direct = list(c.consume(h.W / generic.FILE, base["files"][generic.FILE]))
    control = {r["i"]: r for r in direct}
    assert len(control) == len(direct) == base["calls"]
    assert set(control) == {
        j
        for j, k in enumerate(plans)
        if k["kind"] == "direct" and k["print"] == "standard"
    }
    address = {r["ordinal"]: (r["book"], r["page"]) for r in targets}
    diagnostic = {
        r["ordinal"]: measurable(lib, address[r["ordinal"]], r) for r in targets
    }
    next_ = {}
    for book in h.BOOKS:
        ids = [r["ordinal"] for r in targets if r["book"] == book and r["eligible"]]
        for x, y in zip(ids, ids[1:] + ids[:1], strict=True):
            assert address[x] != address[y]
            next_[x] = y
    grades = []
    issued = 0
    for i, (query, data) in enumerate(zip(plans, chosen, strict=True)):
        assert data["i"] == i and query["edition"] == data["edition"]
        subject = query["target"]
        title, page = address[subject]
        target = targets[subject]
        match = diagnostic[subject]
        assert title == data["edition"] and target["eligible"]
        row = dict(
            i=i,
            target=subject,
            kind=query["kind"],
            language=query["language"],
            twin_id=query["pair"],
            print=query["print"],
            edition=title,
            reference_page=page,
            observed=match,
        )
        if i in control:
            old = control[i]
            assert old["edition"] == title
            if old["order"]:
                assert sorted(old["order"]) == list(
                    range(1, sum(ed == title for ed, k in lib.by_id) + 1)
                )
            row["generic"] = dict(
                rejected=not bool(old["order"]),
                right=old["order"][:1] == [page],
                top5=page in old["order"][:5],
                selected=old["order"][:1],
            )
        for arm in emit.STAGES:
            reading = data["responses"][arm]
            q = reading["question"]
            scores = dict(
                nominated=q["nominated"] is not None,
                pointer=q["nominated"] == target["head"],
            )
            for k, result in reading["selections"].items():
                address_key = None
                if result["answer"] is not None:
                    item = result["answer"]
                    address_key = (item["edition"], item["page"])
                    assert result["status"] == "ready" and result["packet"] in packets
                    assert len(packets[result["packet"]]["boxes"]) == len(
                        lib.by_id[address_key]["record"]["items"]
                    )
                    issued += 1
                correct = address_key == address[subject]
                output = correct and match["geometry"]
                scores[k] = dict(
                    issued=address_key is not None,
                    status=result["status"],
                    chosen=address_key,
                    page=correct,
                    complete=output,
                    caption=output and match["captions"],
                    top5=any(
                        (p["edition"], p["page"]) == address[subject]
                        for p in result["top"]
                    ),
                    next_address=address_key == address[next_[subject]],
                )
            row[arm] = scores
        grades.append(row)
    assert issued == record["issued"] == tally["checks"]["unique"]
    return grades


def table(rows, mode):
    stats = dict(n=len(rows))
    for name in emit.STAGES:
        batch = [r[name][mode] for r in rows]
        pos = {
            flag: sum(r[flag] for r in batch)
            for flag in (
                "issued",
                "top5",
                "page",
                "complete",
                "caption",
                "next_address",
            )
        }
        stats[name] = dict(
            **pos,
            pointer=sum(r[name]["pointer"] for r in rows),
            nominated=sum(r[name]["nominated"] for r in rows),
            status=dict(Counter(r["status"] for r in batch)),
        )
    return stats


def splits(rows, mode):
    result = {}
    for tag, part in (
        (
            "direct",
            [r for r in rows if r["kind"] == "direct" and r["language"] != "glyph"],
        ),
        (
            "isolated",
            [r for r in rows if r["kind"] == "direct" and r["language"] == "glyph"],
        ),
        ("twin", [r for r in rows if r["kind"] == "pair"]),
    ):
        result[tag] = dict(total=table(part, mode))
        for face in PRINTS:
            block = [r for r in part if r["print"] == face]
            result[tag][face] = table(block, mode)
            for lang in LETTERS:
                if tag != "isolated":
                    result[tag][lang + "_" + face] = table(
                        [r for r in block if r["language"] == lang], mode
                    )
    return result


def paired_table(rows, mode):
    twin = [r for r in rows if r["kind"] == "pair"]
    keys = sorted({r["twin_id"] for r in twin})
    x = np.zeros((len(keys), 2, 3), dtype=np.int32)
    for j, k in enumerate(keys):
        for lidx, lang in enumerate(LETTERS):
            block = [r for r in twin if r["twin_id"] == k and r["language"] == lang]
            assert (
                len(block) == 4 and len({(r["print"], r["target"]) for r in block}) == 4
            )
            assert len({r["target"] for r in block}) == 2 and {
                r["print"] for r in block
            } == set(PRINTS)
            for a, arm in enumerate(emit.STAGES):
                x[j, lidx, a] = all(r[arm][mode]["complete"] for r in block)
    assert len(twin) == len(keys) * 8
    return x


def contrast(x):
    assert x.shape[1:] == (2, len(emit.STAGES))
    n = len(x)
    rng = np.random.Generator(np.random.PCG64(h.SEED))
    draws = rng.integers(n, size=(10000, n))
    result = dict(
        units=n,
        denominator=2 * n,
        scores={
            key: dict(
                zh=int(x[:, 0, j].sum()),
                en=int(x[:, 1, j].sum()),
                both=int(x[:, :, j].all(axis=1).sum()),
                total=int(x[:, :, j].sum()),
            )
            for j, key in enumerate(emit.STAGES)
        },
    )
    for j, arm in enumerate(emit.STAGES[:-1]):
        y = x[:, :, 2] - x[:, :, j]
        avg = y.mean(axis=1)
        limits = np.quantile(avg[draws].mean(axis=1), [0.025, 0.975])
        result[arm] = dict(
            gain=int((y > 0).sum()),
            loss=int((y < 0).sum()),
            difference=float(avg.mean()),
            language_delta=y.sum(axis=0).tolist(),
            interval=limits.tolist(),
            passed=bool(limits[0] > 0 and (y.sum(axis=0) > 0).all()),
        )
    return result


def change(sample, mode="own_all"):
    gains = Counter()
    for route in ("single", "parent"):
        a = [r["pair"][mode]["complete"] for r in sample]
        b = [r[route][mode]["complete"] for r in sample]
        gains[route] = dict(
            gain=sum(x and not y for x, y in zip(a, b, strict=True)),
            loss=sum(y and not x for x, y in zip(a, b, strict=True)),
        )
    return dict(n=len(sample), **gains)


def report(rows):
    vis = {}
    for r in rows:
        vis[r["target"]] = r["observed"]
    one = dict(
        n=len(vis),
        present=sum(v["status"] == "ready" for v in vis.values()),
        aligned=sum(v["geometry"] for v in vis.values()),
        with_labels=sum(v["captions"] for v in vis.values()),
        caption_cells=sum(v["caption_cells"] for v in vis.values()),
        cells=sum(v["expected"] for v in vis.values()),
    )
    own = {}
    for mode in ["own_all", "both_all", "own_last", "both_last"]:
        own[mode] = dict(
            split=splits(rows, mode), paired=contrast(paired_table(rows, mode))
        )
    typed = [r for r in rows if "generic" in r]
    base = {}
    losses = {}
    reduced = {}
    for lang in (*LETTERS, "glyph", "all"):
        part = [r for r in typed if lang == "all" or r["language"] == lang]
        base[lang] = dict(
            n=len(part),
            **{
                key: sum(r["generic"][key] for r in part)
                for key in ("right", "top5", "rejected")
            },
        )
        for face in PRINTS:
            direct = [
                r
                for r in rows
                if r["print"] == face
                and r["kind"] == "direct"
                and (lang == "all" or r["language"] == lang)
            ]
            losses[lang + "_" + face] = change(direct)
    for arm in emit.STAGES:
        reduced[arm] = {}
        for scope in emit.SCOPES:
            events = Counter()
            for r in rows:
                a, b = (r[arm][scope + "_" + m] for m in emit.MODES)
                events["changed"] += a["chosen"] != b["chosen"]
                for field in ("complete", "page"):
                    events["gain_" + field] += a[field] and not b[field]
                    events["loss_" + field] += b[field] and not a[field]
            reduced[arm][scope] = dict(events)
    return dict(
        observed=one, scores=own, baseline=base, changes=losses, column_effect=reduced
    )


def decision(books):
    by = {}
    for key, stats in books.items():
        table = stats["scores"]["own_all"]
        paired = table["paired"]
        direct, alone = [table["split"][tag]["total"] for tag in ("direct", "isolated")]
        use = {
            arm: all(2 * part[arm]["complete"] > part["n"] for part in (direct, alone))
            for arm in emit.STAGES
        }
        delta = direct["pair"]["complete"] - direct["single"]["complete"]
        combined = delta + alone["pair"]["complete"] - alone["single"]["complete"]
        # Preserve the limit on sentences as well as the full direct group.
        competent = paired["scores"]["pair"]["total"] > paired["denominator"] / 2
        held = 20 * delta >= -direct["n"] and 20 * combined >= -(
            direct["n"] + alone["n"]
        )
        by[key] = dict(
            direct=use,
            role_gain=paired["single"]["passed"],
            role_majority=competent,
            sentence_change=delta / direct["n"],
            all_direct_change=combined / (direct["n"] + alone["n"]),
            retained=held,
        )
    passed = all(
        r["direct"]["pair"] and r["role_gain"] and r["role_majority"] and r["retained"]
        for r in by.values()
    )
    preferred = next(
        (
            name
            for name in ("single", "parent")
            if all(r["direct"][name] for r in by.values())
        ),
        None,
    )
    return dict(
        books=by,
        role=passed,
        course="pair" if passed else preferred,
        experimental_only=not passed and preferred is None,
    )


def main(pin, control):
    tick, bind = h.begin(
        "result",
        h.path("seal"),
        h.path("emit"),
        h.path("generic"),
        h.path("directory"),
        h.R / "emit.py",
        h.R / "score.py",
        h.R / "turns.py",
        h.R / "directory.py",
        h.R / "generic.py",
    )
    tally = h.read("seal", pin)
    assert tally["verified"]
    record = h.read("emit", tally["emit"])
    baseline = h.read("generic", control)
    d, index = directory.get(record["directory"])
    assert d["review"] == record["review"] == baseline["review"]
    refs, queries = references(record["review"])
    rows = analyse(record, tally, refs, queries, index, baseline)
    reports = {
        book: report([r for r in rows if r["edition"] == book]) for book in h.BOOKS
    }
    final = decision(reports)
    c.rows(h.W / FILE, rows)
    h.publish(
        "result",
        tick,
        bind,
        seal=pin,
        control=control,
        files=h.seal(FILE),
        books=reports,
        decision=final,
        seed=h.SEED,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
