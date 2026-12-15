"""Recount the candidate addresses, original crops and directional choices without grades."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import fitz
import numpy as np
from numcodecs import blosc
import torch

from research import emit_ilm_role as emit, audit_ilm_pairs as audit
from research.ilm_biography_data import sha, read, write, check, unpack
from radial.stream_folio import Glyph, Folio
from radial.ilm import paired

book = emit.book
FINAL = emit.data.PUBLIC / "verified.json"


def physical(rec, prior, src, bounds, lines, stats):
    wanted = set()
    for k in rec["ordered"]:
        v = rec["fresh"][k] if k in rec["fresh"] else prior["answers"][k][emit.METHOD]
        wanted.update(str(n) for n in v["positions"] if n >= 0)
    extra = rec["cells"]
    check(set(extra) == wanted - set(prior["cells"]), "only fresh ink")
    for key in wanted:
        table, base = (extra, emit.HERE) if key in extra else (prior["cells"], emit.old.OUTPUT)
        z = table[key]
        i, offset = divmod(int(key), 32)
        check(
            i + offset < len(lines) and lines[i] == lines[i + offset] and z["length"] == offset + 1,
            "physical address",
        )
        ink = Folio(
            tuple(Glyph.from_image(src.crop(tuple(map(int, b)))) for b in bounds[i : i + offset + 1])
        )
        raw = []
        for h in z["frames"]:
            data = (base / "pixels" / (h + ".png")).read_bytes()
            check(sha256(data).hexdigest() == h, "frame digest")
            raw.append(data)
        check(Folio.join(raw) == ink and ink.fingerprint == z["visual"], "exact physical original")
        stats["glyphs"] += offset + 1
        stats["strips"] += 1


def raw_scores(rec, hits, lines, stats, drift):
    _, mask = audit.partition(lines)
    path = emit.score(rec["page"])
    check(sha(path) == rec["scores"], "full logits")
    with path.open("rb") as f:
        for ix in emit.batch(len(lines), len(hits)):
            block = emit.old.get_array(f, (len(hits[ix]), 2, len(mask)))
            for k, y in zip(hits[ix], block, strict=True):
                r = rec["fresh"][k]
                check(
                    np.all(np.isfinite(y[:, mask])) and np.all(np.isneginf(y[:, ~mask])),
                    "all valid spans",
                )
                idx = np.argmax(y, axis=-1)
                check(
                    r["positions"] == [int(i) if i != len(mask) - 1 else -2 for i in idx]
                    and r["stop"] == "complete",
                    "greedy positions",
                )
                check(r["logits"] == y.max(axis=-1).tolist(), "winning evidence")
                z = y.astype(float) - y.max(axis=-1)[:, None]
                u = np.exp(z)
                norm = u.sum(1)
                p = 1 / norm
                e = u[:, -1] / norm
                for name, val in (
                    ("absence", e),
                    ("probabilities", p),
                    ("log_probability", -np.log(norm).sum()),
                ):
                    err = float(np.max(np.abs(r[name] - val)))
                    check(err < 0.0003, "score drift")
                    drift[name] = max(drift[name], err)
                stats["potentials"] += y.size
                stats["new_calls"] += 1
        check(not f.read(1), "archive end")


def verify_order(rec, prior, item, stats, drift, sensors, eye, tape):
    keys = list(tape)
    a = emit.block(rec["page"])
    check(sha(a) == rec["directions"], "prediction vectors")
    archived = np.load(a, allow_pickle=False)
    check(archived.shape == (len(sensors), len(keys), 64), "directions")
    # Repeat question inference under different padding and batch partitions.
    # Accumulate address contrasts with independent NumPy binary64 reductions.
    for i in range(0, len(keys), 19):
        alt = emit.directions(keys[i : i + 19], tape, sensors, eye).numpy()
        drift["question"] = max(drift["question"], float(np.max(np.abs(alt - archived[:, i : i + 19]))))
    check(drift["question"] < 0.0003 and np.isfinite(archived).all(), "second pass")
    x = item.page[:, :256]
    features = eye(torch.from_numpy(x).float() / 255.0)[0].double().numpy()

    def g(p):
        i, n = divmod(p, 32)
        sub = slice(i, i + n + 1)
        indices = x[sub].any(-1)
        return features[sub][indices].sum(0) / max(1, indices.sum())

    for j, k in enumerate(keys):
        hit = rec["fresh"][k] if k in rec["fresh"] else prior["answers"][k][emit.METHOD]
        before = hit["positions"]
        check(list(rec["ordered"][k]) == list(emit.ITEMS), "condition order")
        for m, (name, model) in enumerate(zip(emit.ITEMS, sensors, strict=True)):
            recorded = rec["ordered"][k][name]
            p = recorded["positions"]
            check(sorted(before) == sorted(p), "fixed set")
            if -2 in before:
                check(before == p and recorded["agreement"] is None, "absence")
                stats["absent"] += 1
            else:
                raw = np.dot(g(before[0]) - g(before[1]), model.compass.scale.numpy())
                value = float(raw @ archived[m, j].astype(float)) / max(np.linalg.norm(raw), 1.0e-12)
                err = abs(value - recorded["agreement"])
                drift["projection"] = max(drift["projection"], err)
                check(err < 1.0e-10 and p == (before[::-1] if value < 0 else before), "orientation")
                stats["flips"] += p != before
                stats["ties"] += int(value == 0)
            stats["comparisons"] += 1


def check_ledger(split, doc, sensors, press, reader, drift):
    counts = Counter()
    forms = read(emit.data.FORMS)
    for (page, people, prior), rec in zip(emit.inputs(split), unpack(emit.path(split)), strict=True):
        n = page["page"]
        check(n == rec["page"] and rec["prior"] == book.code(prior), "original ledger")
        q = rec["queries"]
        start = len(page["queries"])
        check(q[:start] == page["queries"] and len(q) == 56 * len(people), "enrollment")
        counts["pages"] += 1
        if not page["file"]:
            check(rec["unavailable"], "camera")
            counts["capacity"] += len(q)
            continue
        item, bounds = book.stored(n, page["file"], training=False)
        tape = {k["query"]: item.prompts[i, : item.sizes[i]] for i, k in enumerate(q[:start])}
        for j, v in enumerate(q[start:]):
            stem, slot = divmod(j, 24)
            form, role = divmod(slot, 2)
            case = people[stem]
            text = forms[form][role + 1].format(case["query"])
            check(
                (v["id"], v["view"], v["role"], v["form"])
                == (case["id"], "present", book.KEYS[role], form + 10),
                "item",
            )
            if len(text) > 80:
                check(v["query"] is None, "capacity")
                counts["capacity"] += 1
                continue
            arr, key = press(text, compare=(slot == 0))
            check(v["query"] == key and np.array_equal(tape.setdefault(key, arr), arr), "question image")
        keys = list(tape)
        novel = [k for k in keys if k not in prior["answers"]]
        check(list(rec["fresh"]) == novel and list(rec["ordered"]) == keys, "complete outputs")
        counts.update(physical=len(keys), logical=len(q))
        raw_scores(rec, novel, item.lines, counts, drift)
        photo = book.optics.original(doc[n - 1]).convert("RGBA")
        check(sha256(photo.tobytes()).hexdigest() == page["photo"], "authentic")
        physical(rec, prior, photo, bounds, item.lines, counts)
        verify_order(rec, prior, item, counts, drift, sensors, reader.model.visual, tape)
        if not counts["pages"] % 30:
            print(split, counts["pages"], counts["new_calls"], flush=True)
    return counts


@torch.inference_mode()
def run(pin):
    start = book.optics.begin()
    check(__debug__ and not FINAL.exists(), "new audit")
    blosc.set_nthreads(1)
    release = emit.verified(pin)
    reader = paired.Reader.load(emit.data.WEIGHT, release["config"]["reader"])
    sensors = emit.sensors(reader)
    press = book.Press()
    counts = {}
    drift = Counter()
    with fitz.open(book.source.BOOK) as doc:
        for s in emit.SPLITS:
            c = check_ledger(s, doc, sensors, press, reader, drift)
            r = release["counts"][s]
            check(
                all(
                    c[k] == r[k]
                    for k in ("physical", "logical", "new_calls", "pages", "potentials", "capacity")
                ),
                "totals",
            )
            counts[s] = {k: int(v) for k, v in c.items()}
    report = dict(
        freeze=pin,
        code=sha(Path(__file__)),
        counts=counts,
        drift=drift,
        cost=book.optics.cost(start, 7200),
    )
    write(FINAL, report)
    print(sha(FINAL), counts, drift, report["cost"])


def verified(pin, proof):
    check(sha(FINAL) == proof, "replay hash")
    r = read(FINAL)
    check(r["freeze"] == pin and sha(Path(__file__)) == r["code"], "replay")
    return emit.verified(pin)


if __name__ == "__main__":
    run(*sys.argv[1:])
