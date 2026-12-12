"""Join frozen picture-word replies to actual rendered targets. Recount complete replies."""

from __future__ import annotations
import argparse
from collections import defaultdict, Counter
from hashlib import sha256
import time
import resource
import numpy as np
from radial.stream_local_words import realize
from radial.stream_codec import V, END
from radial.stream_folio import Folio
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.stream_mixed_material import language
from research.stream_interleaved_panel import validate, images, requests, KEY, EVALDIR, PUBLIC, LIMIT
from research.emit_stream_interleaved import FREEZE, sources, path, NAMES, reference_stop, NEAREST

RESULT = PUBLIC / "result.json"
ROWS = EVALDIR / "joined.jsonl.gz"
DRAWS = 10000


def keyed(external):
    if not external or sha(FREEZE) != external:
        raise ValueError("Need the terminal prediction hash")
    h = read(FREEZE)
    if h["sources"] != sources() or set(h["outputs"]) != set(NAMES) or sha(NEAREST) != h["nearest"]:
        raise ValueError("Changed prediction cohort")
    for arm, info in h["outputs"].items():
        if sha(path(arm)) != info["sha256"]:
            raise ValueError("Changed raw answer")
    panel = validate(h["requests"])
    return h, panel


def contrast(clusters, difference):
    d = np.asarray(difference, dtype=np.float64)
    if len(clusters) != len(d) or not len(clusters):
        raise ValueError("Missing paired answers")
    _, ix = np.unique(clusters, return_inverse=True)
    denom = np.bincount(ix)
    values = np.bincount(ix, weights=d)
    rng = np.random.Generator(np.random.PCG64(744104))
    draws = rng.integers(0, len(denom), (DRAWS, len(denom)))
    delta = values[draws].sum(1) / denom[draws].sum(1)
    return dict(
        n=len(d),
        families=len(denom),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        delta=float(np.mean(d)),
        interval=np.percentile(delta, [2.5, 97.5]).tolist(),
    )


def verify_action(ids, stop, objects, handles):
    if (
        not 1 <= len(ids) <= LIMIT
        or stop != reference_stop(ids)
        or any(
            not isinstance(i, int)
            or isinstance(i, bool)
            or i < 0
            or i >= V + (0 if handles else objects)
            for i in ids
        )
        or END in ids[:-1]
        or any(END < i < V for i in ids[:-1])
        or (stop == "control" and not handles)
    ):
        raise ValueError("Corrupted actions")


def recover(joint, bank, entry, observation, arm):
    handles = arm in ("parent", "handles")
    ids = observation["actions"]
    stop = observation["stop"]
    verify_action(ids, stop, len(bank), handles)
    if stop == "control":
        if arm != "parent":
            raise ValueError("Illegal internal role")
        # Keep the control in the original ids. It has no visible spelling.
        packed = joint.code.pack(ids)
        if joint.code.recover(packed).ids != tuple(ids):
            raise ValueError("Damaged parent action")
        ids = ids[:-1]
    out = realize(joint, bank, ids, handles=handles)
    # A malformed byte sequence still renders. Such spellings cannot score.
    if stop != "control" and out.stop != stop:
        raise ValueError("Incorrect termination")
    values = [entry["objects"][i] for i in out.addresses]
    expected = [bank.cells[i] for i in out.addresses]
    expected_set = {g.digest for g in bank.cells}
    recovered = [g for g in out.visual.cells if g.digest in expected_set]
    if len(recovered) != len(expected):
        raise ValueError("Unexpected image at output")
    for a, b in zip(recovered, expected, strict=True):
        if (a.width, a.height, a.rgba) != (b.width, b.height, b.rgba):
            raise ValueError("Address changed at the pixel boundary")
    return dict(
        surface=out.visual.fingerprint,
        ids=observation["actions"],
        images=values,
        bytes_ok=out.valid_utf8,
        cells=len(out.visual),
        stop=stop,
        basis=observation["basis"],
        transfer=out.transfer["sha256"],
        address_word_sha=out.transfer["words"],
    )


def join(joint, entry, bank, target, results, nearest):
    valid = target["expected"]
    goal = target["objects"]
    for branch in ("visual", "handles"):
        got = realize(joint, bank, target[branch], handles=branch == "handles")
        if (
            got.visual.fingerprint != valid
            or got.stop != "eos"
            or not got.valid_utf8
            or [entry["objects"][i] for i in got.addresses] != goal
        ):
            raise ValueError("Damaged answer key")
    scored = {}
    for arm, r in results.items():
        closed = r["bytes_ok"] and r["stop"] == "eos"
        scored[arm] = dict(
            **r, whole=closed and r["surface"] == valid, pictures=closed and r["images"] == goal
        )
    row = dict(
        id=entry["id"],
        group=target["group"],
        variant=target["variant"],
        lang=target["language"],
        cluster=target["cluster"],
        task=target["task"],
        input=entry["surfaces"],
        objects=entry["objects"],
        ordinary=sha256(np.array(entry["handles"], "<u2").tobytes()).hexdigest(),
        label=target["label"],
        target=valid,
        selected=goal,
        mixed=any(i < END for i in target["visual"]),
        source_positions={k: len(entry[k]) for k in ("handles", "visual")},
        scores=scored,
    )
    if row["task"] == "hand":
        assigned = nearest.pop(entry["id"])
        associated = target["label"]["key_row"]
        if (
            len(assigned["similar"]) != 8
            or np.argmax(assigned["similar"]) != assigned["row"]
            or entry["objects"][2 * assigned["row"] + 1] != assigned["object"]
            or [entry["objects"][2 * associated + 1]] != goal
        ):
            raise ValueError("Wrong nearest-key comparator")
        row["nearest"] = assigned["object"] == goal[0]
    return row


def arm_summary(items, arm):
    out = [v["scores"][arm] for v in items]
    return dict(
        total=len(out),
        whole=sum(q["whole"] for q in out),
        pictures=sum(q["pictures"] for q in out),
        stopped=sum(q["stop"] == "eos" for q in out),
        capped=sum(q["stop"] == "cap" for q in out),
        control=sum(q["stop"] == "control" for q in out),
        valid=sum(q["bytes_ok"] for q in out),
        images=sum(len(q["images"]) for q in out),
        positions=sum(len(q["ids"]) for q in out),
    )


def scores(items):
    clusters = [v["cluster"] for v in items]
    summary = dict(
        n=len(items),
        mixed=sum(v["mixed"] for v in items),
        clusters=len(set(clusters)),
        arms={a: arm_summary(items, a) for a in NAMES},
    )
    if "nearest" in items[0]:
        summary["nearest"] = sum(r["nearest"] for r in items)
    for arm in ("handles", "hidden", "parent"):
        summary["vs_" + arm] = contrast(
            clusters,
            [int(q["scores"]["visual"]["whole"]) - int(q["scores"][arm]["whole"]) for q in items],
        )
    return summary


def changes(items, variant1, variant2):
    groups = defaultdict(dict)
    for c in items:
        groups[c["group"]][c["variant"]] = c
    if any(set(g) != {variant1, variant2} for g in groups.values()) or 2 * len(groups) != len(items):
        raise ValueError("Expected one pair per group")
    pairs = [(g[variant1], g[variant2]) for g in groups.values()]
    if any(
        a["cluster"] != b["cluster"] or a["target"] == b["target"] or a["lang"] != b["lang"]
        for a, b in pairs
    ):
        raise ValueError("Invalid exchange")
    clusters = [a["cluster"] for a, b in pairs]
    out = dict(n=len(pairs), same_input_tokens=sum(a["ordinary"] == b["ordinary"] for a, b in pairs))
    for name in NAMES:

        def original(second, first):
            q = second["scores"][name]
            return q["bytes_ok"] and q["stop"] == "eos" and q["surface"] == first["target"]

        results = [(a["scores"][name], b["scores"][name]) for a, b in pairs]
        out[name] = dict(
            both=sum(a["whole"] and b["whole"] for a, b in results),
            changed_pixels=sum(a["surface"] != b["surface"] for a, b in results),
            changed_actions=sum(a["ids"] != b["ids"] for a, b in results),
            first=sum(a["whole"] for a, b in results),
            second=sum(b["whole"] for a, b in results),
            old_target_on_change=sum(original(b, a) for a, b in pairs),
            vs_old_target=contrast(
                clusters, [int(a["scores"][name]["whole"]) - int(original(b, a)) for a, b in pairs]
            ),
        )
    return out


def ceiling(rows):
    """Best possible hits from an input token sequence alone, on this panel."""
    items = defaultdict(list)
    for r in rows:
        if r["task"] == "hand" and r["variant"] == "different":
            if len(r["selected"]) != 1 or len(r["objects"]) != 17 or r["mixed"]:
                raise ValueError("Expected an eight-way legend with unique query")
            items[r["ordinary"]].append(r)
    results = []
    for g in items.values():
        # Only the visible table position could provide this unencoded answer.
        ids = [r["objects"].index(r["selected"][0]) for r in g]
        count = Counter(ids)
        if set(count) - set(range(1, 16, 2)):
            raise ValueError("A supposed correspondence uses a key as a value")
        blind = max(count.values())
        matches = {a: sum(t["scores"][a]["whole"] for t in g) for a in NAMES}
        sizes = {a: len({tuple(t["scores"][a]["ids"]) for t in g}) for a in NAMES}
        if any(matches[a] > blind and sizes[a] == 1 for a in NAMES):
            raise ValueError("Contradiction with anonymous-address ceiling")
        results.append(
            dict(
                language=g[0]["lang"],
                n=len(ids),
                row_counts=[count[2 * j + 1] for j in range(8)],
                maximum=blind,
                matches=matches,
                distinct_action_strings=sizes,
            )
        )
    return dict(
        total=sum(r["n"] for r in results), maximum=sum(r["maximum"] for r in results), groups=results
    )


def dashboard(rows):
    output = {}
    interventions = {}
    for category in ("en", "zh", "all"):
        data = [r for r in rows if category == "all" or r["lang"] == category]
        buckets = defaultdict(list)
        for r in data:
            k = r["task"]
            item = r["variant"][:-1] if k == "reading" else r["variant"]
            buckets[k + "." + item].append(r)
        output[category] = {k: scores(v) for k, v in buckets.items()}
        detail = interventions[category] = {}
        for name, left, right in (
            ("hand", "different", "exchange"),
            ("stage_single", "single", "single_swap"),
            ("stage_order", "ordered", "reverse"),
            ("stage_swap", "ordered", "exchange"),
            ("span", "whole0", "whole1"),
            ("letter", "part0", "part1"),
        ):
            task = "reading" if name in ("span", "letter") else "hand" if name == "hand" else "history"
            subset = [r for r in data if r["task"] == task and r["variant"] in (left, right)]
            if subset:
                detail[name] = changes(subset, left, right)
        hand = detail["hand"]
        if hand["same_input_tokens"] != hand["n"]:
            raise ValueError("A nonvisual cue reveals the question change")
    main = output["all"]["hand.different"]
    delta = interventions["all"]["hand"]["visual"]["vs_old_target"]
    lexical = main["vs_handles"]
    field = {}
    for arm in ("visual", "hidden"):
        diagnostics = [r["scores"][arm]["basis"] for r in rows]
        field[arm] = dict(
            decisions=sum(len(r["scores"][arm]["ids"]) for r in rows),
            max_delta=max(v["slot_error"] for v in diagnostics),
            max_logp_delta=max(v["logp_error"] for v in diagnostics),
            mode_changes=sum(v["mode_changes"] for v in diagnostics),
        )
    counts = Counter(r["label"]["size"] for r in rows if r["task"] == "reading")
    return dict(
        token_bound=ceiling(rows),
        scores=output,
        changes=interventions,
        field=field,
        images_recovered={a: sum(len(r["scores"][a]["images"]) for r in rows) for a in NAMES},
        select_sizes={str(k): v for k, v in sorted(counts.items())},
        admitted=main["clusters"] >= 40 and lexical["interval"][0] > 0 and delta["interval"][0] > 0,
        primary=dict(adapted=lexical, exchanged=delta, clusters=main["clusters"]),
    )


def evaluate(pin):
    t = time.monotonic()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    h, panel = keyed(pin)
    glyphs = images(panel)
    prompts = requests(panel, glyphs)
    responses = {a: list(load_rows(path(a), h["outputs"][a]["sha256"])) for a in NAMES}
    _, joint = language()
    # Close every original emission through its addresses before joining the key.
    redone = []
    for i, entry in enumerate(prompts):
        bank = Folio(tuple(glyphs[j] for j in entry["objects"]))
        if any(len(v) != len(prompts) or v[i]["id"] != i for v in responses.values()):
            raise ValueError("Missing or reordered emission")
        redone.append({a: recover(joint, bank, entry, rows[i], a) for a, rows in responses.items()})
    nearest = {v["id"]: v for v in load_rows(NEAREST, h["nearest"])}
    rows = []
    for i, (entry, answers, key) in enumerate(
        zip(prompts, redone, load_rows(KEY, panel["private"]), strict=True)
    ):
        if key["id"] != i:
            raise ValueError("Missing key")
        bank = Folio(tuple(glyphs[j] for j in entry["objects"]))
        rows.append(join(joint, entry, bank, key, answers, nearest))
    if nearest:
        raise ValueError("Surplus nearest assignments")
    result = dashboard(rows)
    record = save_rows(ROWS, rows)
    write(
        RESULT,
        dict(
            predictions=pin,
            roster=h["requests"],
            rows=record,
            requests=len(rows),
            seconds=time.monotonic() - t,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            **result,
        ),
    )
    print(RESULT, sha(RESULT), result["admitted"], result["primary"])
    for name, k in result["scores"]["all"].items():
        print(name, k["n"], [k["arms"][a]["whole"] for a in NAMES], k.get("nearest"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions")
    evaluate(p.parse_args().predictions)
