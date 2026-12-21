"""Join the authenticated competitions after both output conditions close."""

from __future__ import annotations
import sys
import numpy as np
from research.idiom_paths import emit as released, assess as old, source
from . import study as s, free as e, frozen, choices, seal
from .free import held, p, c

SEEDS = (1200446, 1200447)
METHODS = (*e.ARMS, "exchanged")
CONDITIONS = (
    ("mixture", "letters"),
    ("mixture", "exchanged"),
    ("mixture", "binding"),
    ("mixture", "table"),
    ("binding", "table"),
    ("mixture", "original"),
)
M = e.ARMS.index("mixture")


def next_in_group(sizes):
    order = np.arange(int(sizes.sum())) + 1
    ends = np.cumsum(sizes)
    order[ends - 1] = ends - sizes
    assert np.array_equal(np.sort(order), np.arange(len(order)))
    return order


def targets(split, sheet, first):
    # Nothing may be fetched or imputed here. The old study must already have
    # opened both authentic files. Validate the upstream blob a second time.
    filename = split + "_answer.csv"
    path = s.old.W / filename
    previous = first["keys"][filename]
    manifest = c.read(s.old.A / "edition.json", s.old.EDITION)
    raw = path.read_bytes()
    if source.compare_blob(raw, manifest["files"][filename]) != previous:
        raise ValueError("Changed answer file")
    return old.decode(raw, sheet["ids"])


def requested_masks(split, ids):
    holes = []
    for item in held.sources(split):
        for para in item["content"]:
            for qid, row in held.blanks(para):
                assert qid == ids[len(holes)]
                holes.append(row.count(None))
    assert len(holes) == len(ids)
    return np.asarray(holes)


def usable(sheet, split):
    sizes = sheet["sizes"]
    exposed = sheet["matches"].any((0, 1, 3))
    clean = ~np.logical_or.reduceat(exposed, np.cumsum(sizes) - sizes)
    holes = requested_masks(split, sheet["ids"])
    erased = (sheet["x"] == 0).sum(-1) - holes
    if erased.min() < 0:
        raise ValueError("Edited missing marks")
    return np.repeat(clean, sizes), erased


def transition(a, b, sizes):
    assert a.dtype == b.dtype == bool
    changes = old.by_group(sizes, a.astype(int) - b)
    return dict(
        gains=int((a & ~b).sum()),
        losses=int((b & ~a).sum()),
        neither=int((~a & ~b).sum()),
        both=int((a & b).sum()),
        improved_groups=int((changes > 0).sum()),
        degraded_groups=int((changes < 0).sum()),
    )


def free_scores(mask, whole, spelled, letters, novel, open_cells, gold_novel):
    seen = ~gold_novel
    return dict(
        n=int(mask.sum()),
        hits=int(whole[mask].sum()),
        spelled=int(spelled[mask].sum()),
        positions=int(letters[mask].sum()),
        novel=int(novel[mask].sum()),
        novel_right=int((whole & mask & novel).sum()),
        open_cells=int(open_cells[mask].sum()),
        unseen_training=int((mask & gold_novel).sum()),
        unseen_hits=int((mask & gold_novel & whole).sum()),
        seen_hits=int((mask & whole & seen).sum()),
    )


def rows(
    sheet, f, book, oldest, heldout, answers, menu, base, gold, clean, erased, seed
):
    sizes = sheet["sizes"]
    group = choices.ordered_rows(sheet)
    assert len(group) == len(gold) and base.shape == gold.shape
    true_pixels = sheet["address_" + s.FACES[f]][group, gold]
    real = menu["ids"][group, gold]
    labels = sheet["phrases"][group, gold]
    new_slot = menu["slots"][group, gold] < 0
    new_label = ~np.isin(labels, book["names"])
    full = (real < s.V).all(-1)
    idx = next_in_group(sizes)
    parts = {}
    for k in ("pixels", "marks", "spelling"):
        parts[k] = np.concatenate((answers[k], answers[k][idx, M : M + 1]), 1)
    keep = parts["marks"] == real[:, None, :]
    assert np.array_equal(keep.all(-1), parts["pixels"] == true_pixels[:, None])
    truth = keep.all(-1)
    text = parts["spelling"] == labels[:, None]
    count = keep.sum(-1)
    novel_ink = {tuple(x) for x in book["phrases" + str(f)].tolist()}

    def novel(array):
        return np.array([tuple(r) not in novel_ink for r in array.tolist()])

    coverage = {k: dict() for k in METHODS}
    same = parts["pixels"][:, M] == parts["pixels"][:, -1]
    strata = {
        "all": np.ones_like(full),
        "fully_visible": full & (erased == 0),
        "training_glyphs": full,
        "intact_context": erased == 0,
        "without_pretraining_match": clean,
        "unseen_text": new_label,
        "unseen_ink": new_slot,
        "off_alphabet": ~full,
    }
    for k, method in enumerate(METHODS):
        missing = (parts["marks"][:, k] == 0).sum(-1)
        foreign = novel(parts["marks"][:, k]) & (missing == 0)
        if method in ("binding", "table") and (foreign.any() or missing.any()):
            raise ValueError("Lexicon violation")
        for tag, mask in strata.items():
            coverage[method][tag] = free_scores(
                mask, truth[:, k], text[:, k], count[:, k], foreign, missing, new_slot
            )
        coverage[method]["complete"] = old.distribute(sizes, truth[:, k])["complete"]
        coverage[method]["hits_per_group"] = float(
            (old.by_group(sizes, truth[:, k]) / sizes).mean()
        )
    supplied = {}
    chosen = np.column_stack([menu["index"], base])
    correct = chosen == gold[:, None]
    for k, method in enumerate((*p.METHODS, "bridge")):
        supplied[method] = old.distribute(sizes, correct[:, k]) | dict(
            without_pretraining_match=int(correct[clean, k].sum()),
            visible=int(correct[strata["fully_visible"], k].sum()),
            off_alphabet=int(correct[~full, k].sum()),
            unseen=int(correct[new_slot, k].sum()),
        )
    bridge = oldest["reports"][heldout]["methods"][s.FACES[f] + ".meaning"]["methods"][
        "bridge"
    ]["independent"]["full"]
    assert all(supplied["bridge"][k] == v for k, v in bridge.items())
    moves = {}
    totals = {}
    for a, b in CONDITIONS:
        ja, jb = METHODS.index(a), METHODS.index(b)
        key = a + "_" + b
        moves[key] = transition(truth[:, ja], truth[:, jb], sizes) | dict(
            changed=int((parts["pixels"][:, ja] != parts["pixels"][:, jb]).sum())
        )
        totals[key] = old.by_group(sizes, truth[:, ja].astype(int) - truth[:, jb])
        totals[key + "_letters"] = old.by_group(sizes, count[:, ja] - count[:, jb]) / 4
    moves["choice"] = transition(correct[:, M], correct[:, -1], sizes) | dict(
        changed=int((chosen[:, M] != chosen[:, -1]).sum())
    )
    totals["choice"] = old.by_group(sizes, correct[:, M].astype(int) - correct[:, -1])
    assert moves["mixture_exchanged"]["changed"] == int((~same).sum())
    a = old.limits(sizes, np.stack(list(totals.values()), axis=1), seed)
    ci = dict(zip(totals, a, strict=True))
    special = np.logical_or.reduceat(new_slot, np.cumsum(sizes) - sizes)
    profile = dict(
        gaps=len(gold),
        groups=len(sizes),
        new_marks=int(new_slot.sum()),
        new_spelling=int(new_label.sum()),
        groups_with_unseen=int(special.sum()),
        ignored_glyphs=int(erased.sum()),
        repeated_gold_indices=sum(
            int(len(set(gold[end - sz : end])) < sz)
            for sz, end in zip(sizes, np.cumsum(sizes), strict=True)
        ),
        unique_answers=len(set(true_pixels.tolist())),
        unmatched=int(clean.sum()),
        unpaired=int((sizes == 1).sum()),
        mean_open_probability=float(np.exp(-np.logaddexp(0, answers["weight"])).mean()),
    )
    return dict(
        profile=profile, free=coverage, offered=supplied, moves=moves, limits=ci
    )


def decide(tables, params):
    if set(tables) != {k + "_" + f for k in s.SPLITS for f in s.FACES}:
        raise ValueError("Incomplete conditions")

    def low(key):
        return min(rep["limits"][key][1] for rep in tables.values())

    return dict(
        joint=low("mixture_letters") > 0
        and low("mixture_exchanged") > 0
        and min(row["limits"]["mixture_letters_letters"][0] for row in tables.values())
        >= 0,
        portable=params["binding"] < params["table"] and low("binding_table") > -0.02,
        open_path=low("mixture_binding") > 0,
        multiple_choice=low("choice") > 0,
    )


def main(pin):
    t = s.begin("result")
    _, b, (bank, bundle, fit, prior) = seal.admit(pin)
    b |= s.bind(s.D / "result.py")
    results = {}
    for split, seed in zip(s.SPLITS, SEEDS, strict=True):
        sheet = held.dataset(bank, split)
        clean, erased = usable(sheet, split)
        gold = targets(split, sheet, prior)
        for f, face in enumerate(s.FACES):
            name = e.name(split, f)
            answers = frozen.read(name)
            menu = seal.read(name)
            with np.load(
                released.RESULTS / released.name(split, face, "meaning"),
                allow_pickle=False,
            ) as z:
                base = z["answers"][:, 0, 0]
            key = split + "_" + face
            results[key] = rows(
                sheet,
                f,
                bundle,
                prior,
                split,
                answers,
                menu,
                base,
                gold,
                clean,
                erased[f],
                seed,
            )
            print(
                key,
                results[key]["free"]["mixture"]["all"],
                results[key]["offered"]["mixture"],
                flush=True,
            )
    gates = decide(results, fit["parameters"])
    seal.admit(pin)
    s.finish(
        "result", t, b, seal=pin, seeds=SEEDS, draws=10000, tables=results, gates=gates
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
