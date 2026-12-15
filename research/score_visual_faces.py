"""Check original RGBA deliveries then count the fixed two-print endpoints."""

from __future__ import annotations
from collections import Counter, defaultdict
from io import BytesIO
from time import perf_counter
from pathlib import Path
from zipfile import ZipFile
import gzip
import json
import sys

import numpy as np
from PIL import Image

from radial.form_material import BASE, DATA, sha, read
from radial.form_reader import Answer
from radial.form_link import Link
from radial.stream_folio import Glyph
from research.form_catalogues import Books
from research.chronicle_requests import RESERVE
from research.prepare_visual_faces import NATIVE, save
from research.read_visual_faces import (
    FOLDER,
    MODES,
    PRIVATE_DIR,
    FREEZE,
    RESERVATION,
    bindings,
    sources,
    views,
    present,
)

SEED = 813481
LEDGER = FOLDER / "decisions.jsonl.gz"
RESULT = FOLDER / "result.json"


def reference(pages):
    signed = json.loads(read(BASE / "freeze.json", NATIVE))
    log = DATA / "deliveries/responses.jsonl.gz"
    read(log, signed["files"][log.name])
    result = {}
    with gzip.open(log) as stream:
        for line in stream:
            row = json.loads(line)
            face, view, uid = row["id"].split("/", 2)
            if face in ("serif", "mixed") and view == "original" and uid in pages:
                assert (face, uid) not in result
                result[face, uid] = (row["question"], row["joint"]["legal"])
    assert Counter(k[0] for k in result) == {"serif": 6882, "mixed": 3872}
    return result


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["view"], r["split"], r["lang"]].append(r)
    out = {}
    for (view, split, lang), block in sorted(groups.items()):
        results = {}
        for m in MODES:
            totals = Counter()
            for r in block:
                totals.update({k: int(v) for k, v in r[m].items()})
            results[m] = dict(totals)
        d = dict(n=len(block), methods=results)
        if split == "page" and lang in ("en", "zh"):
            families = defaultdict(list)
            for r in block:
                families[r["rank"]].append([int(r[m]["whole"]) for m in MODES])
            assert len(families) == 256 and all(len(g) == 5 for g in families.values())
            fm = np.array([families[i] for i in sorted(families)]).mean(axis=1)
            rowsums = np.array([sum(r[m]["whole"] for r in block) for m in MODES])
            assert np.allclose(rowsums / len(block), fm.mean(axis=0))
            rng = np.random.Generator(np.random.PCG64(SEED))
            indices = rng.integers(len(fm), size=(10_000, len(fm)))
            shifts = fm[:, 2, None] - fm[:, :2]
            sample = shifts[indices].mean(axis=1)
            d["families"] = len(fm)
            d["gain"] = {}
            for i, m in enumerate(MODES[:2]):
                wins = sum((r["whole"]["whole"] and not r[m]["whole"]) for r in block)
                losses = sum((r[m]["whole"] and not r["whole"]["whole"]) for r in block)
                d["gain"][m] = dict(
                    delta=float(shifts[:, i].mean()),
                    ci=np.quantile(sample[:, i], [0.025, 0.975]).tolist(),
                    wins=wins,
                    losses=losses,
                )
        out["/".join((view, split, lang))] = d
    return out


def decision(results, differences):
    close = {}
    harms = {}
    improvement = {}
    for view in ("primary", "sans", "subject", "alternating"):
        missing = [v for k, v in results.items() if k.startswith(view + "/absent/")]
        assert sum(x["n"] for x in missing) == 1056
        harms[view] = sum(v["methods"]["whole"]["served"] for v in missing)
        for lang in ("zh", "en"):
            row = results[view + "/page/" + lang]
            count = row["methods"]["whole"]["whole"]
            assert row["n"] == 1280
            close[view + "/" + lang] = (
                count - results["primary/page/" + lang]["methods"]["whole"]["whole"]
            )
            if view == "sans":
                for m, z in row["gain"].items():
                    improvement[lang + "/" + m] = z["ci"][0] > 0
    return dict(
        whole_arm=(
            not differences["primary/whole"]
            and min(close.values()) >= -12
            and max(harms.values()) < 1056 * 0.05
            and all(improvement[language + "/raw"] for language in ("en", "zh"))
        ),
        differences_from_serif=close,
        absent_served=harms,
        strict_sans_gains=improvement,
    )


def open_output(pin):
    freeze = json.loads(read(FREEZE, pin))
    assert freeze["bindings"] == bindings()
    assert set(freeze["files"]) == {"predictions.jsonl.gz", "cells.zip"}
    for name, h in freeze["files"].items():
        read(PRIVATE_DIR / name, h)
    return freeze


def rows_and_pixels(frozen):
    bank = set()
    with ZipFile(PRIVATE_DIR / "cells.zip") as z:
        assert len(z.namelist()) == frozen["unique_images"]
        for key in z.namelist():
            with Image.open(BytesIO(z.read(key))) as im:
                g = Glyph.from_image(im)
            assert key == g.digest + ".png" and g.digest not in bank
            bank.add(g.digest)
    return bank


def main(pin):
    if not __debug__ or LEDGER.exists() or RESULT.exists():
        raise ValueError("Need a new checked run")
    t = perf_counter()
    freeze = open_output(pin)
    keys = rows_and_pixels(freeze)
    cases = sources()
    original = reference(set(c["id"] for c in cases))
    book = Books(json.loads(read(RESERVE, RESERVATION)), archive=False)
    board = book.page(False, "serif", "original")
    link = Link(board.keys)
    seen = set()
    rows = []
    differences = Counter()
    example = []
    with gzip.open(PRIVATE_DIR / "predictions.jsonl.gz") as stream:
        planned = ((view, item) for view, part in views(cases) for item in part)
        for (view, c), obs in zip(planned, map(json.loads, stream), strict=True):
            i = c["id"]
            f = present(c, view)
            assert obs["question"] == f.fingerprint and obs["id"] == i and obs["view"] == view
            assert set(obs["answers"]) == set(MODES)
            want = book.teacher(c)
            absent = c["split"] == "absent"
            assert absent == (want is None)
            if not absent:
                target = list(c["request"])
                expected = Answer(c["at"], want, tuple(target), True, None)
                ideal = expected.return_stream(board, f, book.images.bytes)
            entry = dict(id=i, view=view, lang=c["lang"], rank=c["rank"], split=c["split"])
            for mode, r in obs["answers"].items():
                p, fields, errors = link.decode(bytes.fromhex(r["wire"]), len(f))
                assert not any(errors) and p == r["position"] and list(fields) == r["slots"]
                assert r["stop"] and link.encode(p, fields).hex() == r["wire"]
                ans = Answer(p, r["page"], fields, True, None)
                got = ans.return_stream(board, f, book.images.bytes)
                assert [g.digest for g in got.cells] == r["cells"] and r["returned"] == ans.items(board)
                assert got.cells[0] == f.cells[p]
                seen.update(r["cells"])
                if view == "primary" or (view == "sans" and mode == "raw"):
                    prior, ref = original["serif" if view == "primary" else "mixed", i]
                    assert obs["question"] == prior
                    changed = [
                        k
                        for k in ("position", "page", "slots", "stop", "returned", "cells")
                        if r[k] != ref[k]
                    ]
                    differences[view + "/" + mode] += bool(changed)
                    if changed:
                        example.append(dict(id=i, view=view, mode=mode, fields=changed))
                served = ans.row is not None
                a = entry[mode] = dict(position=p == c["at"], served=served, stop=True)
                if not absent:
                    a.update(heading=ans.row == want, plan=list(fields) == target, delivery=got == ideal)
                    a["whole"] = all(a[k] for k in ("position", "heading", "plan", "stop", "delivery"))
            rows.append(entry)
            if len(rows) % 4096 == 0:
                print(len(rows), round(perf_counter() - t, 2), flush=True)
    assert keys == seen and freeze["rows"] == len(rows) == 18498
    table = summary(rows)
    result = decision(table, differences)
    assert open_output(pin) == freeze
    with gzip.GzipFile(str(LEDGER), "xb", mtime=0) as g:
        for row in rows:
            g.write((json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n").encode())
    print(result, flush=True)
    save(
        RESULT,
        dict(
            freeze=pin,
            signed_prior=NATIVE,
            decisions=sha(LEDGER.read_bytes()),
            comparison=table,
            rule=result,
            differences=differences,
            examples=example[:24],
            cases=len(rows),
            images=len(seen),
            outcomes=len(MODES) * len(rows),
            seconds=perf_counter() - t,
            script=sha(Path(__file__).read_bytes()),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
