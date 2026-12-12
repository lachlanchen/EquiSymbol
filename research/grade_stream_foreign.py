"""Assess complete free answers and full-resolution image subsequences.

The paired reading statistic weights languages equally and resamples article
titles *jointly*. Empty language draws are replaced, not assigned a score.
"""

from __future__ import annotations
from collections import defaultdict
import sys
import time
import numpy as np

from radial.stream_folio import Folio
from radial.stream_foreign_words import output
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.stream_foreign_material import lexicons
from research.stream_foreign_panel import FOLD, PUBLIC, LIMIT, verify, choose
from research.emit_stream_foreign import (
    FREEZE,
    CONDITIONS,
    authorize,
    file,
    result,
    raw_input,
    make_requests,
    producers,
    fingerprint,
    stop,
)
from research.stream_interleaved_panel import KEY
from research.grade_stream_interleaved import ROWS as SMALL_ROWS, RESULT as SMALL_RESULT

RESULT = PUBLIC / "result.json"
ROWS = FOLD / "validation.jsonl.gz"
DRAWS = 10000
SEED = 20261226
VARIANTS = (*CONDITIONS, "native", "native_handles", "native_hidden", "native_parent")
COUNTERFACTUALS = (
    ("hand", "different", "exchange"),
    ("hand", "different", "reorder"),
    ("history", "single", "single_swap"),
    ("history", "ordered", "reverse"),
    ("history", "ordered", "exchange"),
    ("reading", "whole0", "whole1"),
    ("reading", "part0", "part1"),
)


def auth(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("require external prediction hash")
    h = read(FREEZE)
    q, panel, indices = verify(h["panel"])
    if (
        h["bindings"] != producers()
        or set(h["files"]) != set(CONDITIONS)
        or h["n"] != len(indices)
        or h["limit"] != LIMIT
        or set(h["replies"]) != {"direct", "handles"}
    ):
        raise ValueError("incomplete release")
    for arm, x in h["replies"].items():
        if sha(result(arm)) != x:
            raise ValueError("wrong answer file")
        m = authorize(h["panel"], arm)
        if any(h["files"][k] != p for k, p in m["files"].items()):
            raise ValueError("unbound outputs")
    return h, q, panel, indices


def reconstruct(arm, entry, bank, record, request, native, partner):
    if (
        record["id"] != entry["id"]
        or record["source"] != entry["bank"]
        or record["prompt"] != fingerprint(partner.code, request)
    ):
        raise ValueError("incorrect question")
    actions = record["actions"]
    if request is None:
        if record["stop"] != "capacity" or actions or record["length"] is not None:
            raise ValueError("failed capacity accounting")
        return dict(images=[], stop="capacity", bytes_ok=False, surface=None, ids=[], cells=0)
    if len(request.prompt) != record["length"] or stop(actions) != record["stop"]:
        raise ValueError("wrong response boundary")
    r = output(partner, native, bank, actions, handles=arm == "handles")
    wanted = [bank.cells[i] for i in r.addresses]
    seen = {g.digest for g in bank.cells}
    found = [g for g in r.visual.cells if g.digest in seen]
    if (
        r.stop != record["stop"]
        or len(wanted) != len(found)
        or any(
            (a.width, a.height, a.rgba) != (b.width, b.height, b.rgba)
            for a, b in zip(found, wanted, strict=True)
        )
    ):
        raise ValueError("unfaithful output")
    return dict(
        images=[entry["objects"][i] for i in r.addresses],
        stop=r.stop,
        bytes_ok=r.valid_utf8,
        surface=r.visual.fingerprint,
        ids=actions,
        cells=len(r.visual),
        delivery=r.transfer["sha256"],
        raw=r.raw,
    )


def paired(rows, other, bilingual=False, metric="whole", draws=DRAWS):
    langs = ("en", "zh") if bilingual else ("all",)
    keys = sorted({r["cluster"] for r in rows})
    if not keys or draws < 1:
        raise ValueError("empty sample")
    # Per-cluster gains, losses and counts in each language.
    tab = np.zeros((len(keys), len(langs), 3), dtype="i8")
    for r in rows:
        i = keys.index(r["cluster"])
        j = langs.index(r["lang"]) if bilingual else 0
        a, b = (r["scores"][k][metric] for k in ("direct", other))
        tab[i, j] += [int(a and not b), int(b and not a), 1]
    actual = tab.sum(0)
    if actual[:, 2].min() == 0:
        raise ValueError("absent language")

    def difference(arr):
        return ((arr[..., 0] - arr[..., 1]) / arr[..., 2]).mean(-1)

    outs = []
    left = draws
    discarded = 0
    rng = np.random.Generator(np.random.PCG64(SEED))
    while left:
        sample = tab[rng.integers(0, len(keys), (left, len(keys)))].sum(1)
        mask = (sample[:, :, 2] > 0).all(1)
        vals = difference(sample[mask])
        discarded += left - len(vals)
        outs.append(vals)
        left -= len(vals)
    interval = np.quantile(np.concatenate(outs), [0.025, 0.975])
    return dict(
        groups=len(keys),
        n=len(rows),
        draws=draws,
        seed=SEED,
        replaced=discarded,
        delta=float(difference(actual)),
        interval=interval.tolist(),
        by_language={
            lang: dict(gains=int(g), losses=int(m), n=int(n), delta=float((g - m) / n))
            for lang, (g, m, n) in zip(langs, actual, strict=True)
        },
    )


def summary(rows):
    m = {}
    for key in VARIANTS:
        data = [r["scores"][key] for r in rows]
        m[key] = dict(
            whole=sum(s["whole"] for s in data),
            pictures=sum(s["pictures"] for s in data),
            terminated=sum(s["stop"] == "eos" for s in data),
            capacity=sum(s["stop"] == "capacity" for s in data),
            invalid=sum(not s["bytes_ok"] and s["stop"] != "capacity" for s in data),
            words=sum(len(s["ids"]) for s in data),
            cells=sum(s["cells"] for s in data),
            original_pictures=sum(len(s["images"]) for s in data),
        )
    return dict(n=len(rows), clusters=len(set(r["cluster"] for r in rows)), arms=m)


def transitions(rows, a, b):
    groups = defaultdict(dict)
    for r in rows:
        if r["variant"] in (a, b):
            if r["variant"] in groups[r["group"]]:
                raise ValueError("duplicate variant")
            groups[r["group"]][r["variant"]] = r
    pairs = [(g[a], g[b]) for g in groups.values()]
    if any(x["cluster"] != y["cluster"] or x["lang"] != y["lang"] for x, y in pairs):
        raise ValueError("wrong pairs")

    def describe(name):
        v = [(x["scores"][name], y["scores"][name]) for x, y in pairs]
        return dict(
            both=sum(i["whole"] and j["whole"] for i, j in v),
            both_pictures=sum(i["pictures"] and j["pictures"] for i, j in v),
            first_only=sum(i["whole"] and not j["whole"] for i, j in v),
            second_only=sum(j["whole"] and not i["whole"] for i, j in v),
            changed=sum(i["surface"] != j["surface"] for i, j in v),
        )

    return dict(
        n=len(pairs),
        same_reference=sum(i["target"] == j["target"] for i, j in pairs),
        arms={k: describe(k) for k in VARIANTS},
    )


def score(rows):
    partial = [r for r in rows if r["task"] == "reading" and r["variant"].startswith("part")]
    hand = [r for r in rows if r["task"] == "hand" and r["variant"] == "different"]
    reading = paired(partial, "handles", True)
    optical = paired(hand, "hidden")
    comparisons = {}
    interventions = {}
    for lang in ("en", "zh", "all"):
        subset = [r for r in rows if lang == "all" or r["lang"] == lang]
        buckets = defaultdict(list)
        for r in subset:
            tag = r["variant"]
            if r["task"] == "reading":
                tag = tag[:-1]
            buckets[r["task"] + "." + tag].append(r)
            if r["task"] == "reading" and tag == "part" and r["mixed"]:
                buckets["reading.mixed"].append(r)
        comparisons[lang] = {k: summary(v) for k, v in buckets.items()}
        interventions[lang] = {
            task + "." + a + "." + b: transitions([r for r in subset if r["task"] == task], a, b)
            for task, a, b in COUNTERFACTUALS
        }
    return dict(
        primary=dict(partial=reading, different=optical),
        decision=dict(
            direct_advantage=reading["interval"][0] > 0, reads_shapes=optical["interval"][0] > 0
        ),
        sensitivity={
            k: {"reading": paired(partial, k, True), "hand": paired(hand, k)}
            for k in ("noid", "hidden", "handles", "native")
        },
        tables=comparisons,
        paired=interventions,
        all=summary(rows),
    )


def full(pin, original):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    t = time.perf_counter()
    h, q, panel, indices = auth(pin)
    if not original or sha(SMALL_RESULT) != original or read(SMALL_RESULT)["predictions"] != q["native"]:
        raise ValueError("need matching native grades")
    glyphs, rows = raw_input(panel, indices)
    native, partner = lexicons()
    # Reconstruct every mixed reply from the raw emissions, then open references.
    reconstructed = {}
    wanted = set(indices)
    for arm in CONDITIONS:
        prompts = make_requests(native, partner, rows, arm == "handles")
        responses = load_rows(file(arm), h["files"][arm])
        out = {}
        for entry, request, r in zip(rows, prompts, responses, strict=True):
            bank = Folio(tuple(glyphs[i] for i in entry["objects"]))
            out[entry["id"]] = reconstruct(arm, entry, bank, r, request, native, partner)
        if set(out) != wanted:
            raise ValueError("incomplete replies")
        reconstructed[arm] = out
        print("verified", arm, len(out), round(time.perf_counter() - t, 2), flush=True)
    groups, info = choose(load_rows(KEY, panel["private"]))
    if groups != indices or info != q["counts"]:
        raise ValueError("enrollment changed")
    native_rows = [r for r in load_rows(SMALL_ROWS, read(SMALL_RESULT)["rows"]) if r["id"] in wanted]
    gold = [r for r in load_rows(KEY, panel["private"]) if r["id"] in wanted]
    joined = []
    for entry, small, ref in zip(rows, native_rows, gold, strict=True):
        ix = entry["id"]
        if (
            small["id"] != ix
            or ref["id"] != ix
            or small["target"] != ref["expected"]
            or small["selected"] != ref["objects"]
            or small["objects"] != entry["objects"]
            or not small["selected"]
            or small["input"] != entry["surfaces"]
            or small["lang"] != ref["language"]
            or any(small[k] != ref[k] for k in ("task", "cluster", "variant", "group"))
        ):
            raise ValueError("changed source or reference")
        results = {}
        for arm in CONDITIONS:
            r = reconstructed[arm][ix]
            ok = r["stop"] == "eos" and r["bytes_ok"]
            whole = ok and r["surface"] == small["target"]
            pictures = ok and r["images"] == small["selected"]
            if whole and not pictures:
                raise ValueError("untracked picture")
            results[arm] = dict(**r, whole=whole, pictures=pictures)
        for a in ("visual", "handles", "hidden", "parent"):
            results["native" if a == "visual" else "native_" + a] = small["scores"][a]
        joined.append(
            {
                k: small[k]
                for k in (
                    "id",
                    "task",
                    "cluster",
                    "group",
                    "lang",
                    "variant",
                    "mixed",
                    "target",
                    "selected",
                )
            }
            | dict(scores=results)
        )
    report = score(joined)
    ledger = save_rows(ROWS, joined)
    write(
        RESULT,
        dict(
            frozen=pin,
            native=original,
            rows=ledger,
            program=sha(__file__),
            duration=time.perf_counter() - t,
            **report,
        ),
    )
    print("complete", sha(RESULT), report["primary"], report["decision"])
    for k, v in report["tables"]["all"].items():
        print(k, v["n"], [z["whole"] for z in v["arms"].values()])


if __name__ == "__main__":
    full(*sys.argv[1:])
