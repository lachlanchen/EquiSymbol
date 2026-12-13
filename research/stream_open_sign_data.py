"""Enroll only historical training shapes and unambiguous prints. No labels enter embeddings."""

from hashlib import blake2b, sha256
from collections import defaultdict, Counter
from time import perf_counter
from pathlib import Path
import sys
import numpy as np

from research.stream_heritage import PUBLIC as PRIOR, TEMP, TARGET, read, write, roster, sha
from research.train_stream_sign import DERIVED
from research.emit_stream_inline import cpu, receipt
from radial.glyph_sign import outline

OUT = PRIOR / "open"
LOCAL = TARGET / "open"
PLAN = OUT / "plan.md"
PINS = {
    PLAN: "5c66afb86a1d8571a3f1aad6ce3be556a7605035438a91fd5688edc86f5a5e00",
    TEMP: "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2",
    PRIOR / "printed.json": "ecbab20eaa90fe0cb5c3eb0df18faf61c1279a4253d6e2ce5d19352ecc52b8a6",
    Path("radial/glyph_sign.py"): "1e898aafb249f23dbe49e802ea673cfd9eec42612af013992c5fa7bc9f2b39a6",
    Path(
        "research/stream_heritage.py"
    ): "68c05d23f49d95a72ac71f3bea0271b1f2d0ff592f1dd3fb9a53e172de7d7221",
}
REPORT = OUT / "selection.json"
SETTINGS = ("partial", "full")


def order(key, txt):
    return sha256(f"open-sign/{key}/{txt}".encode()).hexdigest()


def reserved(c):
    return int(order(843001, c), 16) % 5 == 0


def bindings():
    if not __debug__ or any(sha(p) != h for p, h in PINS.items()):
        raise ValueError("Study or historical inputs changed")
    q = read(TEMP)
    assert all(
        sha(TARGET / x) == h
        for x, h in q["files"].items()
        if x.startswith("fit.") or x == "alphabet.json"
    )
    assert sha(DERIVED) == read(PRIOR / "printed.json")["output"]
    return {str(p): sha(p) for p in [*PINS, Path("research/stream_open_sign_data.py")]}


def manifests():
    abc = read(TARGET / "alphabet.json")
    held = np.array([reserved(c) for c in abc])
    forms = defaultdict(list)
    blocked = set()
    y = []
    stage = []
    for j, r in enumerate(roster("fit")):
        k = r["label"]
        assert k >= 0 and r["c"] == abc[k]
        forms[k].append((order(843002, r["shape"]), j, r["shape"]))
        if held[k]:
            blocked.add(r["shape"])
        y.append(k)
        stage.append(r["stage"])
    y = np.array(y, np.int32)
    stage = np.array(stage, np.int32)
    assert len(y) == 249524 and set(stage[stage < 0]) <= {-100}
    ordered = sorted(forms, key=lambda k: order(843003, min(forms[k])[2]))
    examples = [sorted(forms[k]) for k in ordered]
    assert len(ordered) == 12480
    print_data = np.load(DERIVED)
    yprint = print_data["labels"]
    printable = np.flatnonzero(yprint >= 0)
    masks = [blake2b(outline(img), digest_size=16).hexdigest() for img in print_data["ink"][printable]]
    exclude = set()
    seen = {}
    for i, d in zip(printable, masks, strict=True):
        if seen.setdefault(d, yprint[i]) != yprint[i]:
            exclude.add(d)
    unambiguous = np.array([d not in exclude for d in masks])
    kept = np.array([d not in blocked for d in masks])
    pc = Counter()
    for setting in SETTINGS:
        partial = setting == "partial"
        admit = np.flatnonzero(~held[y]) if partial else np.arange(len(y))
        allowed = unambiguous & (~held[yprint[printable]] & kept if partial else True)
        idx = printable[allowed]
        sublabels = np.union1d(y[admit], yprint[idx])
        # Assign training classes in pseudorandom order, unrelated to character number.
        classes = np.array(sorted(sublabels, key=lambda k: order(843005, abc[k])), np.int32)
        dense = np.full(len(abc), -1, np.int32)
        dense[classes] = np.arange(len(classes))
        if partial:
            assert not held[classes].any() and (dense[y[held[y]]] < 0).all()
        arrays = dict(
            rows=admit.astype(np.int32),
            prints=idx.astype(np.int32),
            labels=dense[y[admit]],
            letters=dense[yprint[idx]],
            stages=stage[admit],
        )
        assert np.amin(arrays["labels"]) >= 0 and np.amin(arrays["letters"]) >= 0
        np.savez(LOCAL / (setting + ".npz"), **arrays)
        np.save(LOCAL / (setting + "-mapping.npy"), classes)
        pc[setting] = dict(
            earlier=int(len(admit)),
            printed=int(len(idx)),
            labels=int(len(classes)),
            earlier_classes=len(np.unique(y[admit])),
            printed_classes=len(np.unique(yprint[idx])),
        )
    m = held[ordered]
    n = np.array([len(b) for b in examples])
    ptr = np.cumsum([0, *n])
    items = np.array([z[1] for b in examples for z in b], np.int32)
    np.savez(LOCAL / "bank.npz", classes=np.array(ordered, np.int32), novel=m, offsets=ptr, items=items)
    assert np.array_equal(y[items], np.repeat(ordered, n)) and len(np.unique(items)) == len(y)
    return dict(
        settings=dict(pc),
        novel_slots=int(m.sum()),
        novel_ink=int(n[m].sum()),
        one=int((n[m] == 1).sum()),
        at_least_five=int((n[m] >= 5).sum()),
        original_unambiguous=len(printable),
        ambiguous_centered=int((~unambiguous).sum()),
        authorized_print_shared_with_reserved=int(
            (~kept & ~held[yprint[printable]] & unambiguous).sum()
        ),
    )


def verify(pin):
    if not pin or sha(REPORT) != pin or read(REPORT)["pins"] != bindings():
        raise ValueError("Unverified origin of the optical split")
    q = read(REPORT)
    if any(sha(LOCAL / f) != p for f, p in q["files"].items()):
        raise ValueError("Damaged optical split")
    return q


def main():
    start = perf_counter()
    cg = cpu()
    if REPORT.exists() or LOCAL.exists():
        raise FileExistsError("Registered split exists")
    pins = bindings()
    LOCAL.mkdir()
    counts = manifests()
    files = {f.name: sha(f) for f in sorted(LOCAL.iterdir())}
    write(REPORT, dict(pins=pins, files=files, counts=counts, cost=receipt(cg, start)))
    print(sha(REPORT), counts, flush=True)


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("Run without arguments")
    main()
