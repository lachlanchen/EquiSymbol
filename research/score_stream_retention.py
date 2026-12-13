"""Authenticate the complete visual release, then grade each archived output through ink."""

from __future__ import annotations

from collections import Counter
import sys
from time import perf_counter
from research import emit_stream_retention as emit
from research import score_stream_insertion as old
from research import score_stream_referents as previous
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

prior = emit.prior
ref = previous.ref
HISTORY = "13b0c615a2286fed57e6378be7d9cc592c1334fad75074673e7252bc4876c3f9"
BASELINE = "f598145018121e6c06b253038f4da946afe7c2603d2d3979218391db2a9673e0"
SCORES = emit.panel.ROOT / "grade.jsonl.gz"
REPORT = emit.panel.PUB / "measurements.json"


def close(pin):
    if not pin or not __debug__ or sha(emit.FREEZE) != pin:
        raise ValueError("Need external release digest")
    cfg = read(emit.FREEZE)
    meta = cfg["meta"]
    assert meta == emit.identity(meta["release"])
    assert cfg["identity"] == prior.bind(meta)
    owners, physical = Counter(), Counter()
    assert len(cfg["files"]) == emit.TOTAL
    for i, mark in enumerate(cfg["files"]):
        obs, owner = emit.restore(i, cfg["identity"], mark)
        owners[owner] += 1
        physical.update(k for k, r in obs["results"].items() if "reply" in r)
    assert (
        dict(owners) == cfg["owners"] and dict(physical) == cfg["written"] and physical["spell"] == 1024
    )
    assert sha(previous.REPORT) == BASELINE
    first = read(previous.REPORT)
    assert first["code"] == previous.code() and first["freeze"] == emit.before.FIRST
    assert sha(old.REPORT) == HISTORY
    middle = read(old.REPORT)
    assert middle["old_measurements"] == BASELINE and middle["freeze"] == emit.FIRST
    assert all(sha(path) == hash_ for path, hash_ in middle["code"].items())
    return cfg


def inserted(a, row, tag, text, entries):
    q = a.see(text)
    old.source(a, q, row)
    subject = entries[tag["family"]]
    assert prior.h(text) == tag["digest"] and subject["family"] == tag["group"]
    head = subject["raw"]["c"]
    out = {k: tag[k] for k in ("id", "family", "form", "reverse")}
    out.update(task="inserted", key=head, rows={}, detail={})
    for arm, r in row["results"].items():
        key = r["call"]["raw"]
        doc = a.model.shelf.lookup(key) if key else None
        page_id = prior.h(doc.text()) if doc else None
        item = dict(r, literal=key, found=doc.head if doc else None, entry=page_id)
        word, method, page = previous.literal(a, arm, q, item)
        out["rows"][arm] = dict(
            title=word == head, entry=bool(page and page.head == head), returned=page is not None
        )
        out["detail"][arm] = dict(
            literal=word,
            visible=item["found"],
            method=method,
            position=old.point(r),
            over=bool(word and head in word and word != head),
        )
    return out


def recheck(n, obs, first, marks, grade):
    orig, _ = emit.before.restore(n, marks["identity"], marks["files"][n])
    assert obs["source"] == orig["source"] and obs["streams"] == orig["streams"]
    for arm in ("paired", "intact"):
        p = obs["results"][arm]
        prev = orig["results"][arm]
        assert old.point(p) == old.point(prev) and p["title"] == prev["title"]
        for part in ("rows", "detail"):
            shared = first[part][arm]
            assert all(grade[part][arm][k] == v for k, v in shared.items())
    for k in set(first) - {"rows", "detail", "task"}:
        assert first[k] == grade[k]
    assert (first["task"] == "inserted" and grade["task"] == "fresh") or first["task"] == grade["task"]


def run(pin):
    t = perf_counter()
    cg = cpu()
    assert not REPORT.exists() and not SCORES.exists()
    cfg = close(pin)
    print("Closed all releases", perf_counter() - t, flush=True)
    runtime = cfg["meta"]["writer"]
    middle = read(emit.before.FREEZE)
    middle_grades = iter(load_rows(old.SCORES, read(old.REPORT)["scores"]))
    assert middle["identity"] == prior.bind(middle["meta"])
    insertions, oldtext = emit.before.panel.verified(emit.before.ROSTER)
    earlier = read(prior.FREEZE)
    manifest, qs = emit.panel.verified(emit.ROSTER)
    entries, _ = previous.projected_rows()
    oldgrades = load_rows(previous.SCORES, read(previous.REPORT)["scores"])
    a, _ = ref.Model.load(ref.DEPLOY, device="cpu", expected=runtime["writer"]["parent"]["card"])
    shelf = a.model.shelf
    records = []

    def next_case():
        n = len(records)
        if n % 200 == 0:
            print(n, round(perf_counter() - t, 2), flush=True)
        return emit.restore(n, cfg["identity"], cfg["files"][n])[0]

    try:
        with prior.history.reader("test", pictures=False) as alt:
            lib = {"fit": shelf, "test": alt}
            assert {k: x.identity for k, x in lib.items()} == runtime["indices"]
            for (item, u, original), grade, mark in zip(
                prior.cases(), oldgrades, earlier["files"], strict=True
            ):
                original_row, _ = prior.recover(earlier["identity"], item, original, mark)
                a.model.shelf = lib[item["index"]]
                obs = next_case()
                checked = old.repeat(a, item, u, original_row, grade, obs)
                recheck(len(records), obs, checked, middle, next(middle_grades))
                records.append(checked)
        assert len(records) == 5234
        a.model.shelf = shelf
        for j, (tag, text) in enumerate(zip(insertions["cases"], oldtext, strict=True)):
            assert j == tag["id"]
            obs = next_case()
            checked = inserted(a, obs, tag, text, entries)
            recheck(len(records), obs, checked, middle, next(middle_grades))
            records.append(checked)
        assert len(records) == emit.OLD and next(middle_grades, None) is None
        for j, (tag, text) in enumerate(zip(manifest["cases"], qs, strict=True)):
            assert j == tag["id"]
            records.append(old.fresh(a, next_case(), tag, text, entries))
    finally:
        a.model.shelf = shelf
        a.close()
    assert len(records) == emit.TOTAL and sha(emit.FREEZE) == pin
    digest = save_rows(SCORES, records)
    info = dict(
        freeze=pin,
        old_measurements=BASELINE,
        insertions=HISTORY,
        roster=emit.ROSTER,
        scores=digest,
        n=len(records),
        code={**read(old.REPORT)["code"], "research/score_stream_retention.py": sha(__file__)},
        cost=receipt(cg, t),
    )
    assert not info["cost"]["swap_bytes"]
    write(REPORT, info)
    print(sha(REPORT), digest, info["cost"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
