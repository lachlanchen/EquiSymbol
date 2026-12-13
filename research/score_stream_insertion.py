"""Authenticate the complete visual release, then grade each archived output through ink."""

from __future__ import annotations

from collections import Counter
import sys
from time import perf_counter
from research import emit_stream_insertion as emit
from research import score_stream_referents as previous
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

prior = emit.prior
ref = previous.ref
BASELINE = "f598145018121e6c06b253038f4da946afe7c2603d2d3979218391db2a9673e0"
SCORES = emit.panel.ROOT / "grade.jsonl.gz"
REPORT = emit.panel.PUB / "measurements.json"


def close(pin):
    if not pin or not __debug__ or sha(emit.FREEZE) != pin:
        raise ValueError("Need external release digest")
    cfg = read(emit.FREEZE)
    meta = cfg["meta"]
    assert meta == emit.identity(*(meta["release"][k]["pin"] for k in emit.fit.ARMS))
    assert cfg["identity"] == prior.bind(meta)
    owners, physical = Counter(), Counter()
    assert len(cfg["files"]) == 6258
    for i, mark in enumerate(cfg["files"]):
        obs, owner = emit.restore(i, cfg["identity"], mark)
        owners[owner] += 1
        physical.update(k for k, r in obs["results"].items() if "reply" in r)
    assert (
        dict(owners) == cfg["owners"] and dict(physical) == cfg["written"] and physical["spell"] == 1024
    )
    assert sha(previous.REPORT) == BASELINE
    first = read(previous.REPORT)
    assert first["code"] == previous.code() and first["freeze"] == emit.FIRST
    return cfg


def source(a, q, row):
    assert ref.same_json(row["source"], ref.capture(q))
    visuals = [q.query.folio] + ([q.seen.folio] if q.question is not None else [])
    for code, stream in zip(row["streams"], visuals, strict=True):
        ref.reopen(a.joint, code, stream)


def point(choice):
    w = choice["call"]["selected"]
    return [w["field"], w["begin"], w["end"]]


def repeat(a, item, u, old, grade, row):
    assert item == grade["item"] and old["source"] == row["source"]
    assert old["streams"] == row["streams"]
    q = prior.intake(a, item, u)
    source(a, q, row)
    previous_call = old["results"]["paired"]
    new = row["results"]["paired"]
    assert point(previous_call) == point(new) and new["title"] == previous_call["title"]
    task = item["task"]
    out = dict(
        task=task,
        id=grade["id"],
        cluster=grade["cluster"],
        lang=grade["lang"],
        reverse=grade.get("reverse"),
        part=grade.get("part"),
        rows={},
        detail={},
    )
    for arm, r in row["results"].items():
        call = r["call"]
        assert call["representation"] == "deictic"
        if task in prior.STREAM:
            metrics, detail = previous.contrast(a, q, item, r, grade["wanted"], grade["index"])
        else:
            # The old questions have range-only records. Recompute dictionary access
            # from the saved range and its actual reading. Never regenerate a reply.
            key = call["raw"]
            doc = a.model.shelf.lookup(key) if key else None
            check = dict(
                r,
                literal=key,
                found=doc.head if doc else None,
                entry=prior.h(doc.text()) if doc else None,
            )
            word, method, page = previous.literal(a, arm, q, check)
            wanted = a.model.shelf.lookup(grade["key"])
            metrics = dict(
                title=(word == grade["key"]),
                entry=bool(page and wanted and page.head == wanted.head),
                returned=page is not None,
            )
            detail = dict(
                literal=word,
                method=method,
                visible=check["found"],
                over=bool(word and grade["key"] in word and grade["key"] != word),
            )
            if task == "name":
                i = grade["index"]
                metrics["span"] = point(r) == ["question", i, i + 1]
                assert not metrics["span"] or metrics["title"]
        if arm == "paired":
            assert all(grade["rows"][arm][k] == v for k, v in metrics.items())
            # Only the original archive has writer decisions on repeated
            # questions. Compare all shared fields and require exactly that scope.
            full = grade["detail"][arm]
            extra = {"stop", "output", "positions"} if task in prior.WRITE else set()
            assert set(full) == set(detail) | extra
            assert {k: full[k] for k in detail} == detail
        out["rows"][arm] = metrics
        out["detail"][arm] = dict(detail, position=point(r))
    return out


def fresh(a, row, tag, words, entries):
    q = a.see(words)
    source(a, q, row)
    subject = entries[tag["family"]]
    assert subject["family"] == tag["group"] and prior.h(words) == tag["digest"]
    head = subject["raw"]["c"]
    targets = ref.get_page(
        a,
        dict(id=subject["id"], group=tag["group"], reverse=bool(tag["reverse"])),
        dict(id=subject["id"], head=head),
        subject,
    )
    assert [t.digest for t in targets[2]] == tag["images"]
    out = dict(
        task="fresh",
        family=tag["family"],
        form=tag["form"],
        reverse=tag["reverse"],
        id=tag["id"],
        key=head,
        rows={},
        detail={},
    )
    for k, d in row["results"].items():
        literal, method, page = previous.literal(a, k, q, d)
        answer = row["results"][d.get("reuse", k)]["reply"]
        actual = ref.reply(a, q, page, answer)
        marks = ref.earned(literal, page, actual, *targets, a.joint.alphabet.words)
        assert marks["title"] == (literal == head) and marks["entry"] == bool(page and page.head == head)
        out["rows"][k] = {
            **{name: bool(marks[name]) for name in ref.METRICS},
            "returned": page is not None,
        }
        out["detail"][k] = dict(
            literal=literal,
            visible=d["found"],
            method=method,
            position=point(d) if k != "spell" else None,
            stop=actual.stop,
            positions=len(actual.visual),
            output=actual.visual.fingerprint,
            over=bool(literal and head in literal and literal != head),
        )
    return out


def run(pin):
    t = perf_counter()
    cg = cpu()
    assert not REPORT.exists() and not SCORES.exists()
    cfg = close(pin)
    print("Closed all releases", perf_counter() - t, flush=True)
    runtime = cfg["meta"]["writer"]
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
                old, _ = prior.recover(earlier["identity"], item, original, mark)
                a.model.shelf = lib[item["index"]]
                records.append(repeat(a, item, u, old, grade, next_case()))
        assert len(records) == 5234
        a.model.shelf = shelf
        for j, (tag, text) in enumerate(zip(manifest["cases"], qs, strict=True)):
            assert j == tag["id"]
            records.append(fresh(a, next_case(), tag, text, entries))
    finally:
        a.model.shelf = shelf
        a.close()
    assert len(records) == 6258 and sha(emit.FREEZE) == pin
    digest = save_rows(SCORES, records)
    info = dict(
        freeze=pin,
        old_measurements=BASELINE,
        roster=emit.ROSTER,
        scores=digest,
        n=len(records),
        code={**previous.code(), "research/score_stream_insertion.py": sha(__file__)},
        cost=receipt(cg, t),
    )
    assert not info["cost"]["swap_bytes"]
    write(REPORT, info)
    print(sha(REPORT), digest, info["cost"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
