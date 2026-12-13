"""Read back both complete lessons, original plates, and all update shapes on CPU."""

from __future__ import annotations
import base64
from collections import Counter
import gzip
import hashlib
import itertools
import sys
from time import perf_counter
import numpy as np
import orjson
import torch
from radial.stream_codec import START, PICTURE, END, USER, ASSISTANT, READ
from radial.stream_edition import CAPTIONS
from research import stream_order_training as program
from research import train_stream_illustrate as prior
from research import recount_stream_excerpt_training as reference
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_shelf import SHELF, reader, scan

F = program.FOLDER
qs = program.qs
data = program.base
OUT = qs.PUB / "training-check.json"
MATERIAL = "806c412edb5a4dee4bb269916f61181006a69a1b4cabb00ca1b0f65fb05d9cbe"


def plans():
    return {
        str(path): sha(path)
        for path in (ref_name(sys.modules[__name__]), ref_name(reference), ref_name(prior), program.FILE)
    }


def ref_name(mod):
    from pathlib import Path

    return Path(mod.__file__).resolve().relative_to(Path.cwd().resolve())


def schedule(fit, meta):
    dummy = torch.arange(meta["images"])[:, None]
    batches = fit.groups(1)
    table = hashlib.sha256()
    count = work = micro = lower = steps = targets = 0
    for g in batches:
        whole = ((int(fit.lengths[g].max()) + 7) // 8) * 8
        count += len(g) * whole
        pieces = list(fit.chunks(g))
        assert np.array_equal(np.concatenate(pieces), g)
        for rows in pieces:
            batch, *_ = prior.batch(fit, rows, dummy, torch.device("cpu"))
            size = batch.ids.numel()
            assert len(rows) == len(batch.ids) and 0 < size <= 8192 and size <= whole * len(rows)
            lower += int(fit.lengths[rows].sum())
            targets += batch.target.numel()
            micro += 1
            work += size
            table.update(np.asarray([*batch.ids.size(), batch.target.numel()], "<u4").tobytes())
        steps += int(len(pieces) > 1)
    assert len(batches) == meta["order"]["updates"] and count == meta["order"]["padded_actions"]
    assert lower == meta["positions"] and targets == meta["supervised"] and lower <= work <= count
    return dict(
        updates=len(batches),
        split_groups=steps,
        micro=micro,
        padded=work,
        upper=count,
        positions=lower,
        supervised=targets,
        shapes=table.hexdigest(),
    )


def paired(group, n, counts):
    first = group[0]
    typ = first[3]
    assert len(group) == (2 if typ in ("fact", "order") else 1)
    assert first[2] == n
    counts[typ] += 1
    if len(group) == 1:
        return
    second = group[1]
    assert first[:4] == second[:4] and first[4] != second[4] and first[5:7] == second[5:7]
    if typ == "fact":
        assert first[8] == second[8] and len(first[7]) == len(second[7]) == 2
        assert first[7][0] == second[7][0]
        a, b = first[7][1], second[7][1]
        assert (a[0], b[0]) == ("definition", "glyph origin") and a[2] != b[2]
    else:
        assert len(first[8]) == len(set(first[8])) == 2
        assert second[8] == first[8][::-1] and second[7] == first[7]


def targets(typ, refs, title, z, stages, wanted):
    quote = [f"{text} [{section}]" for name, section, text in refs]
    if typ == "field":
        assert len(refs) == 1 and not wanted
        return [(refs[0][2], "", ""), (quote[0], "", "")]
    assert wanted and len(set(wanted)) == len(wanted) and min(wanted) >= 0 and max(wanted) < len(stages)
    if typ in ("plain", "fact"):
        assert [stages[j] for j in wanted] == [s for s in CAPTIONS if s in stages]
        assert len(refs) == 2
    if typ == "plain":
        assert refs[1][0] == "glyph origin"
    prefix = title
    if typ == "single":
        assert not refs and len(wanted) == 1
    else:
        assert refs[0][0] == "Mandarin" and 1 <= len(refs) <= 2
        prefix += " " + quote[0]
    pictures = sum((["\n" + CAPTIONS[stages[j]][z] + " ", j] for j in wanted), [])
    opts = [""]
    if len(refs) > 1:
        field = refs[1][0]
        opts = [
            "\n" + label + " — " + quote[1]
            for label in [
                field,
                ("Meaning", "字义")[z] if field == "definition" else ("Origin", "字源")[z],
            ]
        ]
        if field not in ("definition", "glyph origin"):
            opts = opts[:1]
        elif typ in ("fact", "plain") or field == "definition":
            opts = opts[1:]
    return [(prefix, pictures, option) for option in opts]


def inspect_rows(info, late, early):
    vocab = [base64.b64decode(v) for v in read(data.previous.CODEC)["bytes"]]
    excluded = data.exclusions()
    held = qs.cases(program.QUESTIONS)[0]
    tokenizer = qs.docs.language()[1]
    forbidden = {qs.clean(qs.query(tokenizer, v)) for v in held}
    del tokenizer
    assert len(held) == info["held"]
    cuts = np.load(F / "lengths.npy", allow_pickle=False)
    stamps = read(F / "pictures.json")
    ink = np.load(F / "ink.npy", allow_pickle=False)
    assert len(set(stamps)) == len(ink) == len(stamps) == info["images"]
    assert np.array_equal(late.idx, early.idx) and np.array_equal(late.bank, early.bank)
    assert late.seal(1) == early.seal(1) == info["order"]
    hashes = {mode: hashlib.sha256() for mode in ("early", "late")}
    used = set()
    totals = Counter()
    groups = Counter()
    pos = action = addresses = 0
    with reader() as db, gzip.open(F / "links.jsonl.gz", "rb") as fp:
        records = (orjson.loads(line) for line in fp)
        chunks = (list(items) for _, items in itertools.groupby(records, key=lambda v: v[2]))
        group = next(chunks)
        for i, (_, page) in enumerate(scan(SHELF / "fit.db")):
            if group is None or group[0][0] != i:
                continue
            assert page.group not in excluded["families"] and h(page.head) not in excluded["heads"]
            p = page.text()
            sig = h(p)
            assert sig not in excluded["records"]
            images = reference.image_checks(db, page, excluded) if page.pictures else {}
            totals["pages"] += 1
            seen = set()
            while group and group[0][0] == i:
                paired(group, pos // 2, groups)
                for _, record, _, typ, q, z, stages, refs, indices in group:
                    assert sig == record and h(q) not in excluded["questions"] and z in (0, 1)
                    key = qs.clean(q)
                    assert key not in seen and key not in forbidden
                    seen.add(key)
                    assert len(set(stages)) == len(stages) and set(stages) == set(images)
                    for field, number, text in refs:
                        assert 1 <= number <= len(page.sections)
                        value = page.sections[number - 1]["facts"][field]
                        assert value.startswith(text) and text
                        if value != text:
                            assert (
                                field == "glyph origin" and text[-1] in ".!?。？！" and "…" not in text
                            )
                            totals["prefix_quotes"] += 1
                        totals["sources"] += 1
                    article = [p]
                    for j, stage in enumerate(stages):
                        en, zh = CAPTIONS[stage]
                        article += ["\n" + en + " / " + zh + " ", j]
                    prompts = (
                        [START, USER, q, END, READ],
                        [START, PICTURE] + reference.joined(article) + [END, USER, q, END, ASSISTANT],
                    )
                    allowed = targets(typ, refs, page.head, z, stages, indices)
                    task = {
                        "order": "pair",
                        "single": "single",
                        "field": "field",
                        "plain": "series",
                        "fact": "series",
                    }[typ]
                    for k, expected in enumerate(prompts):
                        a, b, c, d, m, u, t = map(int, late.idx[pos])
                        assert a == action and d == addresses and m == u == (len(stages) if k else 0)
                        assert b + (255 if k else 95) <= 1024 and c <= (256 if k else 96)
                        assert data.previous.TASKS[t] == (task if k else "title")
                        assert int(late.lengths[pos]) == b + c - 1
                        left = late.ids[a : a + b + c]
                        right = early.ids[a : a + b + c]
                        hashes["early"].update(right.tobytes())
                        hashes["late"].update(left.tobytes())
                        assert int(left[-1]) == int(right[-1]) == END
                        assert reference.tokens(left[:b], vocab, m) == expected
                        if k == 0:
                            assert np.array_equal(left, right) and reference.tokens(
                                left[b:-1], vocab, m
                            ) == [page.head]
                        else:
                            r, s, t = map(int, cuts[pos // 2])
                            i0 = b + r
                            i1 = i0 + s
                            swap = (
                                left[:i0].tobytes()
                                + left[i1:-1].tobytes()
                                + left[i0:i1].tobytes()
                                + left[-1:].tobytes()
                            )
                            assert right.tobytes() == swap and len(left) == b + r + s + t + 1
                            blocks = [
                                reference.tokens(block, vocab, m)
                                for block in (left[b:i0], left[i0:i1], left[i1:-1])
                            ]
                            assert blocks in [
                                [[head], reference.joined(pics), [quote] if quote else []]
                                for head, pics, quote in allowed
                            ], ("incorrect", pos, typ)
                            if s and t:
                                assert not np.array_equal(left, right)
                                totals["rearranged"] += 1
                            for stage, j in zip(stages, late.bank[d : d + m], strict=True):
                                addr, pixels = images[stage]
                                assert addr == stamps[j] and np.array_equal(ink[j], pixels)
                                used.add(int(j))
                            totals["outputs"] += len(indices)
                        pos += 1
                        action += len(left)
                        addresses += m
                group = next(chunks, None)
                if pos % 100000 == 0:
                    print(pos, flush=True)
        assert group is None and pos == len(late.idx) == 2 * info["requests"] and action == len(late.ids)
    assert totals["outputs"] == info["counts"]["images"]["out"]
    assert addresses == len(late.bank) == info["counts"]["images"]["in"] and len(used) == len(stamps)
    assert (
        dict(groups) == info["counts"]["groups"] and totals["pages"] == info["counts"]["pages"]["used"]
    )
    assert totals["rearranged"] == sum(info["counts"]["reordered"].values())
    token_hashes = {k: h_.hexdigest() for k, h_ in hashes.items()}
    assert (
        token_hashes["late"] == info["assets"]["tokens"]
        and token_hashes["early"] != token_hashes["late"]
    )
    return dict(
        frames=pos, tokens=token_hashes, addresses=addresses, drawings=len(used), groups=groups, **totals
    )


def verify(pin):
    assert __debug__ and sha(OUT) == pin
    info = program.verify(MATERIAL)
    x = read(OUT)
    assert x["data"] == MATERIAL and x["bindings"] == plans()
    return info, x


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert __debug__ and not OUT.exists() and pin == MATERIAL
    info = program.verify(pin)
    late, early = (program.Data(mode) for mode in ("late", "early"))
    result = inspect_rows(info, late, early)
    print("checked", result["frames"], flush=True)
    plan = schedule(early, info)
    print("actual padding", plan, flush=True)
    assert sha(program.FILE) == pin
    write(OUT, dict(data=pin, bindings=plans(), checked=result, schedule=plan, cost=receipt(cg, t)))
    verify(sha(OUT))
    print("verified", sha(OUT))


if __name__ == "__main__":
    main(*sys.argv[1:])
