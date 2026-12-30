"""Check the full reply before reading any answer key.

Only the Poisson column bound and captured ink are required here. No call
to the production selection or learned window code can repair a reply.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
import math
from zipfile import ZipFile

import numpy as np
from PIL import Image
from radial.stream_folio import Glyph
from radial.ilm.tokens import lexicon
from equisymbol.optics import press
from equisymbol.visible_reply import Carrier
from equisymbol import visual_terms as alphabet
from research.turn_memory import seal as old

from . import emit as e, pictures as p, study as s
from .study import c

CUT = math.log(2.0)


def paths(hashes):
    return {arm: s.read("read-" + arm, pin) for arm, pin in hashes.items()}


def payload(arm):
    return arm + "-checked.jsonl.gz"


def restore_keys(a, crops, register_keys, photo):
    # Equal symbols mean equal width, height and bytes. Hashes of source
    # paragraphs and original spellings never enter this operation.
    n = a["n"]
    cuts = np.frombuffer(crops(a["cut"]), "<i4").reshape(n, 5)
    x, y, u, v, k = cuts.T
    assert (
        (x >= 0)
        & (x < u)
        & (u <= photo.width)
        & (y >= 0)
        & (y < v)
        & (v <= photo.height)
        & (k >= -1)
        & (k < len(register_keys))
    ).all()

    def key(i):
        return alphabet.key(Glyph.from_image(photo.crop(cuts[i, :4].tolist())))

    keys = [
        register_keys[code] if code >= 0 else key(i)
        for i, code in enumerate(k.tolist())
    ]
    return keys, cuts


def modes(blob, keys, stored):
    n = len(keys)
    record = np.frombuffer(blob, "<f8")
    sums = record[:96]
    assert (
        n > 0 and len(sums) == 96 and np.isfinite(record).all() and np.all(record >= 0)
    )
    assert math.fsum(sums) == stored["total"] and not sums[n:].any()
    keep = [k + 1 for k, total in enumerate(sums) if total >= CUT * (1.0 - 1.0e-11)]
    assert stored["inspected"] == keep
    omitted = math.fsum(float(sums[k]) for k in range(96) if k + 1 not in keep)
    rates = record[96:].reshape(len(keep), n)
    choices = []
    for length, col in zip(keep, rates, strict=True):
        assert not col[n - length + 1 :].any()
        assert math.isclose(math.fsum(col), float(sums[length - 1]), rel_tol=2.0e-12)
        by_shape = defaultdict(list)
        for j in np.where(col > 0)[0].tolist():
            by_shape[tuple(keys[j : j + length])].append((float(col[j]), -j))
        for proposals in by_shape.values():
            total = math.fsum(x for x, _ in proposals)
            if total > CUT:
                w, m = max(proposals)
                choices.append(
                    dict(
                        start=-m,
                        end=length - m,
                        mass=total,
                        witness=w,
                        places=len(proposals),
                    )
                )
    choices.sort(key=lambda d: (d["start"], d["end"]))
    assert choices == stored["pooled"]
    one = [max(choices, key=lambda a: a["mass"])] if choices else []
    assert stored["single"] == one
    assert [x for x in choices if x["witness"] > CUT] == stored["individual"]
    assert (
        0.0
        <= stored["nearest_gap"]
        <= min((abs(x["mass"] - CUT) for x in choices), default=CUT)
    )
    return omitted


def aliases(printer, keys):
    names = defaultdict(set)
    for g, name in zip(keys, printer, strict=True):
        names[g].add(name)
    return sum(len(h) > 1 for h in names.values())


def ink(a, raw, advance, crops, decode, reg, vocab, log):
    n = a["n"]
    assert 1 <= n <= 4096 and 1 <= a["prompt"] <= 256
    assert all(math.isfinite(v) and v >= 0 for v in a["timings"].values())
    direct = isinstance(raw, str)
    words = cuts = photo = None
    if direct:
        words = alphabet.paint(raw)
        assert n == len(words) and a["cut"] is None and advance is None
        keys = list(map(alphabet.key, words.cells))
        log["shared_input_spelling"] += aliases(raw, keys)
    else:
        with Image.open(BytesIO(raw)) as im:
            photo = im.convert("RGBA")
        keys, cuts = restore_keys(a, crops, vocab, photo)
        log["without_index"] += int((cuts[:, 4] < 0).sum())
    law = a["mode"]
    modes(crops(a["rates"]), keys, law)
    log["tested_columns"] += len(law["inspected"])
    log["columns"] += 96
    log["sites"] += n
    log["items"] += len(a["items"])
    out = []
    for item, target in zip(a["items"], law["pooled"], strict=True):
        i, j = target["start"], target["end"]
        assert (
            item["word"] is None
            and item["n"] == n
            and (item["start"], item["stop"]) == (i, j)
        )
        assert item["probability"] == -math.expm1(-target["mass"])
        log["answer_marks"] += old.pixels(item, decode, (), reg, words, photo, cuts)
        projection = list(range(i, j)) if direct else p.project(item["boxes"], advance)
        log["items_unreadable"] += int(item["text"] is None)
        out.append(
            dict(
                start=i,
                stop=j,
                source=projection,
                text=item["text"],
                address=target["witness"] > CUT,
                single=target in law["single"],
                places=target["places"],
                original=item["original"],
                display=item["display"],
                probability=item["probability"],
            )
        )
    return out


def records(doc, book, fields, reg, vocab, summary, sharing):
    arm = doc["arm"]
    token = lexicon()
    seen = set()
    answers = iter(s.rows(doc, e.listing(arm)))
    counts = {v: Counter() for v in p.VIEWS}
    with ZipFile(s.file(book, p.PAPER)) as printed, ZipFile(
        s.file(doc, e.packet(arm))
    ) as z:

        def read(h):
            blob = z.read(h)
            seen.add(h)
            assert c.digest(blob) == h
            return blob

        @lru_cache(maxsize=128)
        def decode(h):
            return Carrier.receive(token, read(h))

        for item, page, q in p.pairs(fields):
            row = next(answers)
            mode = item["mode"]
            log = counts[mode]
            assert {k: row[k] for k in item} == item
            req = p.material(printed, page, q, mode)
            assert row["source"] == (None if req is None else list(map(c.digest, req)))
            log["all"] += 1
            val = row["answer"]
            err = row["error"]
            if req is None:
                assert val is None and err == "unsupported" and row["elapsed"] is None
                log["missing"] += 1
            else:
                assert 0 <= row["elapsed"] and math.isfinite(row["elapsed"])
            if val is None:
                assert err
                log["errors"] += 1
                selections = None
            else:
                assert req is not None and not err
                if mode == "typed":
                    assert val["prompt"] == len(q["question"])
                    advance = None
                else:
                    advance = np.frombuffer(
                        p.snapshot(printed, page["p"], "advance"), "<f8"
                    ).reshape(-1, 4)
                    assert len(advance) == len(page["passage"])
                selections = ink(val, req[0], advance, read, decode, reg, vocab, log)
                log["empty"] += int(not selections)
                log["answers"] += 1
            code = None if val is None else [val["cut"], val["n"], val["prompt"]]
            name = (mode, item["id"])
            if name not in sharing:
                sharing[name] = code
            else:
                log["optical_change"] += int(code != sharing[name])
            if item["ordinal"] % 500 == 0:
                print(arm, mode, item["ordinal"], len(seen), flush=True)
            yield dict(**item, items=selections, error=err)
        assert next(answers, None) is None
        assert len(z.infolist()) == len(seen) == doc["packets"] and seen == set(
            z.namelist()
        )
    for mode, values in counts.items():
        stat = doc["logs"][mode]["counts"]
        assert values["all"] == stat["records"] == book["questions"]
        for key, k in (
            ("errors", "failure"),
            ("answers", "successful"),
            ("items", "items"),
            ("items_unreadable", "unreadable"),
            ("empty", "refusals"),
            ("missing", "not_printable"),
        ):
            assert values[key] == stat.get(k, 0)
        assert values["answers"] + values["errors"] == values["all"]
    summary[arm] = {k: dict(x) for k, x in counts.items()}


def main(*pins):
    hashes = dict(zip(s.ARMS, pins, strict=True))
    t, b = s.begin(
        "seal",
        *e.files(),
        s.R / "seal.py",
        old.s.R / "seal.py",
        s.E / "visual_terms.py",
        s.E / "optics.py",
        s.E / "visible_reply.py",
        "tests/test_set_seal.py",
        *(s.path("read-" + arm) for arm in s.ARMS),
    )
    assert __debug__
    runs = paths(hashes)
    base = runs["first"]
    book, fits, camera = e.inputs(base["pictures"], base["first"], base["pooled"])
    fields = list(s.rows(book, p.INDEX))
    reg = alphabet.paint(" ").cells + press().cells
    keys = list(map(alphabet.key, reg))
    shares = len(keys) - len(set(keys))
    stats = {}
    outputs = {}
    sharing = {}
    for arm, doc in runs.items():
        assert arm == doc["arm"] and doc["verified"]
        assert all(doc[k] == base[k] for k in ("pictures", "first", "pooled"))
        assert doc["weights"] == dict(
            joint=e.previous.RELEASE,
            model=fits[arm]["files"][arm + ".safetensors"],
            camera=camera,
        )
        outputs[payload(arm)] = c.rows(
            s.W / payload(arm), records(doc, book, fields, reg, keys, stats, sharing)
        )
        assert len(sharing) == len(fields) * len(p.VIEWS)
    s.finish(
        "seal",
        t,
        b,
        verified=True,
        pictures=base["pictures"],
        runs=hashes,
        counts=stats,
        roster=book["roster"],
        register_sites=len(keys),
        register_aliases=shares,
        files=outputs,
        study_bytes=sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file()),
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
