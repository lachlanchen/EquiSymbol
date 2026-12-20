"""Verify the visible crop and every answer before assessing reader performance."""

from collections import Counter, defaultdict
import sys
from zipfile import ZipFile

import numpy as np
from research.consultation import score as old_scores
from . import collect as m
from .collect import old, glance, ink, volume, c, responses, histories
from .prepare import R, W, E, SEED, legacy, TRAIN

RESULT = E / "result.json"
SCORES = W / "scores.jsonl.gz"
DRAWS = 10000


def mark(expected, response, permitted):
    ended = bool(response and response.complete)
    if isinstance(expected, int):
        exact = bool(ended and response.text.strip() == str(expected))
    else:
        exact = old_scores.hit(response, expected, True)
    return dict(
        correct=bool(permitted and exact),
        visible=exact,
        complete=ended,
        cap=bool(response and response.stop == "cap"),
        missing=response is None,
        decisions=len(response.feedback) if response else 0,
    )


def cohort(meta, prior):
    names = ["turns.jsonl.gz", "replies.zip"]
    if set(meta["files"]) != set(names):
        raise ValueError("Incomplete emission set")
    for p in names:
        c.check(m.LOCAL / p, meta["files"][p])
    rows = list(c.consume(m.LOCAL / names[0], meta["files"][names[0]]))
    assert len(rows) == meta["questions"] == 768
    panel = old.s.source(prior["source"])
    drawings = histories.inputs(meta["history"])
    schedule = [dict(**z, task="field") for _, _, z in old.requests(panel)]
    schedule.extend(
        dict(rank=x["rank"], index=j, view=v, task="count")
        for x in drawings
        for j, v in enumerate(old.V)
    )
    for data, required in zip(rows, schedule, strict=True):
        assert all(data[k] == v for k, v in required.items())
    assert len(panel) == 128 and len(drawings) == 128
    seen = set()
    with ZipFile(m.LOCAL / names[1]) as answers:
        for data in rows:
            count = data["task"] == "count"
            expected = {"focus", "full", "shifted"} if count else {"focus", "other"}
            if data["turns"] or count:
                assert set(data["turns"]) == expected
            for part in data["turns"].values():
                assert part["answer"]["limit"] == (32 if count else 64)
                responses.replay(answers, part["answer"], seen)
        assert {k + ".eqg" for k in seen} == set(answers.namelist())
    assert sum(len(x["turns"]) for x in rows) == meta["calls"]
    return panel, drawings, rows[:512], rows[512:]


def verify(page, record, wanted, fixated):
    assert ink.visual_hash(page) == record["source"]
    rules = glance.detect(page)
    assert rules
    every = list(range(len(rules.bands)))
    details = {}
    for mode, t in record["turns"].items():
        crop = t["select"]
        if mode == "full":
            assert (
                crop is None
                and t["source"] == record["source"]
                and t["fixation"] is None
            )
            indices = every
        else:
            assert t["fixation"] == fixated[mode]
            if crop["status"] == "unrecognized":
                assert (
                    not crop["scores"]
                    and not crop["indices"]
                    and t["source"] == record["source"]
                )
                indices = every
            else:
                displacement = int(mode == "shifted")
                computed = glance.select(
                    page, rules, crop["scores"], displace=displacement
                )
                assert old_scores.equal(crop, computed.record())
                assert t["source"] == ink.visual_hash(computed.view)
                indices = crop["indices"]
                # Verify directly against independent cuts on the transmitted scan lines.
                px = np.concatenate(
                    [
                        np.asarray(page)[: rules.top],
                        *(np.asarray(page)[slice(*rules.bands[i])] for i in indices),
                        np.asarray(page)[-8:],
                    ]
                )
                assert np.array_equal(px, np.asarray(computed.view))
        details[mode] = dict(
            taken=len(indices),
            available=len(every),
            all=bool(wanted and set(wanted) <= set(indices)),
            only=bool(wanted and list(indices) == wanted),
            status=crop["status"] if crop else "full",
        )
    if "shifted" in details:
        assert details["focus"]["taken"] == details["shifted"]["taken"]
    return details


def fields(sources, rows, base, archive, answers):
    stored = m.delivered(sources, archive)
    meta = c.read(old.s.SOURCE, base["source"])
    refs = c.consume(old.s.DATA / "references.jsonl.gz", meta["files"]["references"])
    before = old.s.W / "free"
    logged = c.consume(before / "log.jsonl.gz", base["files"]["log.jsonl.gz"])
    with volume.library() as book, ZipFile(
        old.s.W / "openings" / "assets.zip"
    ) as originals, ZipFile(before / "answers.zip") as z:
        for i, (source, goal) in enumerate(zip(sources, refs, strict=True)):
            assert source["rank"] == goal["rank"]
            table = old.named_table(book, source)
            for (x, q, key), rec in zip(
                old.requests([source]), rows[4 * i : 4 * i + 4], strict=True
            ):
                last = next(logged)
                assert all(last[f] == v for f, v in key.items())
                rank, j, v = key["rank"], key["index"], key["view"]
                target = goal["answers"][j]
                op = stored[rank, j, v]
                right = old_scores.replay(book, x, q, op, originals)
                wanted = [
                    k
                    for k, row in enumerate(table.rows)
                    if row.ink.digest == target["ink"]
                ]
                assert len(wanted) == 1
                field = table.rows[wanted[0]]
                assert (
                    field.reading == target["text"] and field.field == target["field"]
                )
                assert old_scores.equal(field.addresses[0], target["address"])
                ev = op["evidence"]
                assert rec["question"] == ev["question"]
                historic = last["turns"]["opened"]
                if ev["status"] == "opened":
                    img = ink.photo(old.fetch(originals, ev["files"]["entry.png"]))
                    assert historic["source"] == ev["sheet"] == rec["source"]
                    passed = {
                        "focus": ev["question"],
                        "other": stored[rank, 1 - j, v]["evidence"]["question"],
                    }
                    fields = verify(img, rec, wanted if right else [], passed)
                    assert (
                        set(fields) == {"focus", "other"}
                        and passed["focus"] != passed["other"]
                    )
                else:
                    assert not rec["turns"] and historic is None and not right
                    fields = {}
                scores = {}
                for mode in ("full", "focus", "other"):
                    t = historic if mode == "full" else rec["turns"].get(mode)
                    reply = (
                        responses.replay(
                            z if mode == "full" else answers, t["answer"], set()
                        )
                        if t
                        else None
                    )
                    scores[mode] = dict(
                        **mark(target["text"], reply, right),
                        positions=t["prompt_positions"] if t else 0,
                    )
                yield dict(
                    **key,
                    task="field",
                    language=q["language"],
                    pool=source["pool"],
                    kind=source["kind"],
                    label=field.field,
                    right_page=right,
                    retained=fields,
                    scores=scores,
                )
        assert next(logged, None) is None


def counts(drawings, rows, answers):
    meta = c.read(histories.OUT, m.HISTORY)
    gold = c.consume(
        histories.DATA / "references.jsonl.gz", meta["files"]["references"]
    )
    with volume.library() as book:
        for i, (x, ref) in enumerate(zip(drawings, gold, strict=True)):
            table, page = m.illustration(book, x)
            wanted = [
                j for j, row in enumerate(table.rows) if row.field in volume.STAGES
            ]
            digests = sorted(table.rows[j].ink.digest for j in wanted)
            assert ref["rank"] == x["rank"] and len(wanted) == ref["counts"]
            assert sorted(ref["originals"]["clear"]) == digests
            for j, v in enumerate(old.V):
                data = rows[2 * i + j]
                text, k = m.count_prompt(x, i, j)
                assert data["lang"] == k
                question = (
                    ink.snapshot(text, serif=True, damage=1 + i % 31)
                    if j
                    else m.r.take(text).picture()
                )
                key = ink.visual_hash(question)
                assert data["question"] == key
                retained = verify(page, data, wanted, dict(focus=key, shifted=key))
                assert (
                    data["turns"]["focus"]["select"]["scores"]
                    == data["turns"]["shifted"]["select"]["scores"]
                )
                scores = {}
                for mode, t in data["turns"].items():
                    reply = responses.replay(answers, t["answer"], set())
                    scores[mode] = dict(
                        **mark(len(wanted), reply, True),
                        positions=t["prompt_positions"],
                    )
                yield dict(
                    rank=x["rank"],
                    index=j,
                    task="count",
                    view=v,
                    language=("en", "zh")[k],
                    target=len(wanted),
                    right_page=True,
                    retained=retained,
                    scores=scores,
                )


def totals(rows):
    summary = {}
    for mode in rows[0]["scores"]:
        stats = {}
        for key in (
            "complete",
            "missing",
            "correct",
            "visible",
            "cap",
            "positions",
            "decisions",
        ):
            stats[key] = sum(r["scores"][mode][key] for r in rows)
        choices = [
            (r["retained"][mode], r["scores"][mode])
            for r in rows
            if mode in r["retained"] and r["right_page"]
        ]
        if choices:
            stats.update(
                selections=len(choices),
                retained=sum(f["all"] for f, _ in choices),
                isolated=sum(f["only"] for f, _ in choices),
                failed_when_isolated=sum(
                    f["only"] and not s["correct"] for f, s in choices
                ),
                visible_rows=sum(f["taken"] for f, _ in choices),
                original_rows=sum(f["available"] for f, _ in choices),
                status=Counter(f["status"] for f, _ in choices),
            )
        summary[mode] = stats
    return dict(
        queries=len(rows),
        correct_entrances=sum(r["right_page"] for r in rows),
        arms=summary,
    )


def contrast(differences, draws):
    d = np.asarray(differences, float)
    return dict(
        delta=float(d.mean()),
        interval=np.quantile(d.mean(1)[draws].mean(1), [0.025, 0.975]).tolist(),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
    )


def report(rows):
    task = rows[0]["task"]
    assert {x["task"] for x in rows} == {task}
    keys = ["view", "language"] + (
        ["kind", "pool", "label"] if task == "field" else ["target"]
    )
    strata = defaultdict(dict)
    for key in keys:
        for part in sorted({r[key] for r in rows}):
            strata[key][str(part)] = totals([r for r in rows if r[key] == part])
    groups = defaultdict(list)
    for r in rows:
        groups[r["rank"]].append(r)
    assert all(len(g) == (4 if task == "field" else 2) for g in groups.values())
    rng = np.random.Generator(np.random.PCG64(SEED))
    ix = rng.integers(len(groups), size=(DRAWS, len(groups)))
    bands = {}
    exact = {}
    for mode in rows[0]["scores"]:
        bands[mode] = np.array(
            [[r["scores"][mode]["correct"] for r in g] for g in groups.values()], int
        )
        exact[mode] = bands[mode].min(1, keepdims=True)
    comparisons = {
        mode: dict(
            observations=contrast(bands["focus"] - e, ix),
            all_correct=contrast(exact["focus"] - exact[mode], ix),
        )
        for mode, e in bands.items()
        if mode != "focus"
    }
    primary = ("full", "other") if task == "field" else ("full",)
    benefits = all(comparisons[q]["observations"]["interval"][0] > 0 for q in primary)
    recall = int(bands["focus"].sum())
    accepted = benefits and (
        recall * 2 > len(rows)
        if task == "count"
        else all(
            m["arms"]["focus"]["correct"] - m["arms"]["full"]["correct"]
            >= -0.03 * m["queries"]
            for k in ("view", "language", "pool")
            for m in strata[k].values()
        )
    )
    return dict(
        task=task,
        **totals(rows),
        entries=len(groups),
        consistent={k: int(v.sum()) for k, v in exact.items()},
        split=strata,
        comparisons=comparisons,
        positive_bounds=benefits,
        passes=accepted,
    )


def elapsed(rows):
    lanes = defaultdict(list)
    for row in rows:
        for k, t in row["turns"].items():
            lanes[k].append([t[n] for n in ("select_s", "layout_s", "write_s")])
    out = {}
    for mode, parts in lanes.items():
        a = np.asarray(parts)
        out[mode] = dict(
            calls=len(parts),
            total_s=float(a.sum()),
            selection_s=float(a[:, 0].sum()),
            layout_s=float(a[:, 1].sum()),
            write_s=float(a[:, 2].sum()),
            median_s=float(np.median(a.sum(1))),
        )
    return out


def run(seal):
    clock = c.start()
    if RESULT.exists() or SCORES.exists():
        raise FileExistsError(RESULT)
    meta = c.read(m.DEST, seal)
    parents, _, _, base, op = m.inputs(meta["fit"])
    assert (
        meta["previous"] == m.OLD
        and meta["history"] == m.HISTORY
        and meta["bindings"] == parents
    )
    panel, drawing, first, second = cohort(meta, base)
    print("confirmed", len(first), len(second), flush=True)
    with ZipFile(m.LOCAL / "replies.zip") as z:
        qa = list(fields(panel, first, base, op, z))
        counting = list(counts(drawing, second, z))
    a = report(qa)
    b = report(counting)
    assert a["correct_entrances"] == 493 and a["arms"]["full"]["correct"] == 356
    assert len(qa) == 512 and len(counting) == 256
    joined = {r["family"] for r in panel} & {r["family"] for r in drawing}
    train_families = {row["family"] for row in legacy.source(TRAIN, "fit")}
    overlap = {
        n: len({s["family"] for s in group} & train_families)
        for n, group in (("field", panel), ("count", drawing))
    }
    files = {
        **parents,
        **c.pins([R / "grade.py", old.s.R / "score.py"]),
        str(m.DEST): seal,
    }
    c.verify(files)
    output = dict(
        seed=SEED,
        draws=DRAWS,
        freeze=seal,
        bindings=files,
        fit_family_overlap=overlap,
        between_tasks=len(joined),
        field=a,
        count=b,
        time=dict(field=elapsed(first), count=elapsed(second)),
        scores=c.rows(SCORES, qa + counting),
        cost=c.cost(clock),
    )
    print("result", c.save(RESULT, output), a["passes"], b["passes"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
