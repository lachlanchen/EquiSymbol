"""Collect unlabelled visual decisions and all logit bands before joining any new answers."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import torch
from radial import stream_votes_reader as models
from radial.stream_passage_pointer import decisions
from radial.stream_unlabelled_reader import ink_output
from research import (
    reserve_stream_votes as data,
    screen_stream_votes as screen,
    train_stream_votes as train,
    emit_stream_parallel as old,
)
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows

SOURCE = "2a64ac8cde08c0a880e54623104762a2c8ea5631a74d3bcd9cab074002b4bffb"
FREEZE = data.PUBLIC / "freeze.json"
DEST = data.HERE / "predictions"
ARMS = ("vote", "off", "teach", "together", "shift", "pages")
SECTIONS = {"baidu": 1369, "en": 850, "zh": 1180, "extra": 903}
FILES = {"answers.jsonl.gz", "answers.zip", *(k + ".logits" for k in ARMS)}
CODE = ["research/emit_stream_votes.py", "radial/stream_votes_reader.py", *train.CODE, *old.CODE]
base = old.base


# The signed training manifest includes a fresh analytic gradient comparison.
@torch.inference_mode(False)
def authenticate(reg, archive, checks, preflight, shift, together, teach, vote):
    if not __debug__ or not reg or sha(train.REG) != reg:
        raise ValueError("Require registration")
    report = read(train.REG)
    assert report == train.manifest(report["compiled"])
    docs = data.signed(SOURCE)
    assert all(v["scope"]["candidates"]["selected"] == SECTIONS[k] for k, v in docs["parts"].items())
    screen.core.opened(archive, SOURCE)
    screen.released(checks, SOURCE, archive)
    assets = base.source_checks()
    evidence = train.earlier.document("find", "shift", shift, base.REG, sha(train.earlier.ADMISSION))
    terminals = dict(together=together, teach=teach, vote=vote)
    checked = data.PUBLIC / "preflight.json"
    assert preflight and sha(checked) == preflight
    confirmation = read(checked)
    assert confirmation["registration"] == reg and confirmation["source"] == SOURCE
    assert (confirmation["language"], confirmation["checks"]) == (archive, checks)
    assert all(sha(f) == v for f, v in confirmation["code"].items())
    paired = []
    for tag, pin in terminals.items():
        target, folder = (train.prev if tag == "together" else train).paths(tag)
        assert pin and sha(target) == pin
        record = read(target)
        assert record["registration"] == (train.FIXED if tag == "together" else reg)
        assert record["initial"] == evidence["final"] != record["final"] and record["ancestor"] == shift
        assert record["arm"] == tag and record["total"] == record["steps"] == report["total"]["steps"]
        assert record["file"] == str(folder / "weights.safetensors") and record["weights"] == sha(
            record["file"]
        )
        assert sha(folder / "history.json") == record["progress"]
        assert sha(folder / "cursor.json") == record["recovery"]
        cursor = read(folder / "cursor.json")
        assert sha(folder / cursor["file"]) == cursor["checkpoint"] == record["checkpoint"]
        assert record.get("learned", record["final"]) == cursor["tensors"]
        if tag != "together":
            paired.append(record["origin"])
            assert record["projection"] == report["projection"] and record["served"] == (
                381666 if tag == "teach" else 394211
            )
    assert len(set(paired)) == 1
    return dict(
        reg=reg,
        preflight=preflight,
        archive=archive,
        checks=checks,
        source=SOURCE,
        shift=shift,
        terminals=terminals,
        base=assets,
        code={f: sha(f) for f in CODE},
    )


def requests():
    assets = data.signed(SOURCE)
    for part, n in SECTIONS.items():
        if part == "extra":
            stream = base.extra.read_source(base.FRESH)
        else:
            stream = data.reopen(part, assets["parts"][part])
        used = set()
        for item, q, p in stream:
            key = item["index"]
            assert key not in used and q == q.strip_labels() and p == p.strip_labels()
            assert 0 < len(q) and 0 < len(p) and len(q) + len(p) <= 960
            assert item["q_pixels"] == q.fingerprint and item["p_pixels"] == p.fingerprint
            used.add(key)
            for mode in ("intact", "erased"):
                yield (
                    dict(
                        section=part,
                        index=key,
                        view=mode,
                        sizes=[len(q), len(p)],
                        q_pixels=item["q_pixels"],
                        p_pixels=item["p_pixels"],
                    ),
                    q,
                    p,
                )
        assert len(used) == n


def counts(rows):
    assert Counter(r["section"] for r in rows) == {k: v * 2 for k, v in SECTIONS.items()}
    assert len(rows) == 2 * sum(SECTIONS.values())
    assert all(list(r["arms"]) == list(r["scores"]) == list(ARMS) for r in rows)
    total = 0
    for r in rows:
        n = r["sizes"][1]
        w = min(n, 96)
        total += w * n - w * (w - 1) // 2
    return total * len(ARMS)


def readers(bind, device):
    terms = bind["terminals"]
    nets = {
        "pages": base.whole.load(base.PAGES, device=device),
        "shift": base.Reader.load("shift", bind["shift"], device=device),
        "together": old.model.load("together", terms["together"], device=device),
        **{a: models.load(a, terms[a], device=device) for a in train.ARMS},
    }
    assert nets["pages"].joint is None
    return nets


def emit(folder, nets):
    def tick():
        torch.cuda.synchronize()
        return perf_counter()

    start = tick()
    used = set()
    rows = []
    times = Counter()
    legal = 0
    source = iter(requests())
    with ExitStack() as stack:
        images = stack.enter_context(ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED))
        files = {k: stack.enter_context((folder / (k + ".logits")).open("xb")) for k in ARMS}
        while pack := list(islice(source, 16)):
            items = [s | dict(arms={}, scores={}) for s, _, _ in pack]
            pairs = [(q, p) for _, q, p in pack]
            rows.extend(items)
            stamp = tick()
            low = nets["shift"].observe(pairs)
            times["camera"] += tick() - stamp
            stamp = tick()
            full = nets["pages"].observe(pairs)
            times["full_camera"] += tick() - stamp
            base.equal_source(low, full)
            low, full = old.erase(low, items), old.erase(full, items)
            base.equal_source(low, full)
            stamp = tick()
            off, votes = nets["vote"].layer.predict_both(low.page, low.bank)
            times["vote_and_off"] += tick() - stamp
            for name in ARMS:
                state = full if name == "pages" else low
                if name == "vote":
                    scores = votes
                elif name == "off":
                    scores = off
                else:
                    stamp = tick()
                    scores = nets[name].layer(state.page, state.bank)
                    times[name] += tick() - stamp
                legal += base.previous.store_logits(name, files[name], items, scores)
                for row, (_, p), route in zip(items, pairs, decisions(scores, state.page), strict=True):
                    out = ink_output(p, route)
                    row["arms"][name] = base.emit_row(out, name, p, images, used)
            if not len(rows) % 512:
                print("recorded", len(rows), round(tick() - start, 2), flush=True)
    assert counts(rows) == legal
    save_rows(folder / "answers.jsonl.gz", rows)
    assert set(p.name for p in folder.iterdir()) == FILES
    return dict(
        questions=len(rows) // 2,
        answers=len(rows) * len(ARMS),
        unique=len(used),
        legal=legal,
        times=times,
        seconds=tick() - start,
        files={k: sha(folder / k) for k in sorted(FILES)},
    )


def collect(*pins):
    start = perf_counter()
    if FREEZE.exists() or DEST.exists():
        raise ValueError("Never rewrite a comparison")
    torch.set_num_threads(1)
    base.previous.fit.data.lens.numerical()
    with train.job(0.64) as owner, TemporaryDirectory(dir=data.HERE) as tmp:
        assert owner.world == 1
        entry = train.energy(owner.gpus)
        bind = authenticate(*pins)
        folder = Path(tmp)
        report = emit(folder, readers(bind, owner.device))
        census = read(data.PUBLIC / "preflight.json")["queries"]
        assert report["answers"] == census["answers"] and report["legal"] == census["legal"]
        assert sum((folder / (k + ".logits")).stat().st_size for k in ARMS) == census["score_bytes"]
        assert authenticate(*pins) == bind
        report.update(
            bindings=bind, energy_mJ=[entry, train.energy(owner.gpus)], cost=train.guard(start, 5400)
        )
        folder.rename(DEST)
        write(FREEZE, report)
        print("frozen", sha(FREEZE), report["answers"], report["cost"])


def recorded(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Need the original external release digest")
    report = read(FREEZE)
    meta = report["bindings"]
    assert meta == authenticate(
        meta["reg"],
        meta["archive"],
        meta["checks"],
        meta["preflight"],
        meta["shift"],
        **meta["terminals"],
    )
    assert report["files"] == {k: sha(DEST / k) for k in sorted(FILES)}
    rows = list(load_rows(DEST / "answers.jsonl.gz", report["files"]["answers.jsonl.gz"]))
    assert report["legal"] == counts(rows) and report["answers"] == len(ARMS) * len(rows)
    return report, rows


if __name__ == "__main__":
    with torch.inference_mode():
        collect(*sys.argv[1:])
