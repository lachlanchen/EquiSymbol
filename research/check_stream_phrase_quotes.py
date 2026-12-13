"""Address the previous quotation questions again. No new gate or fit."""

from __future__ import annotations
from time import perf_counter as clock
import sys
import torch
from research import grade_stream_quotation as grade, emit_stream_quotation as old
from research.emit_stream_phrase import PUB, HOME, FREEZE as PROMPTS
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt
from radial.stream_phrases import restore
from research.stream_runtime import job
from research.stream_foreign_features import resources

PRIMARY = "9b24362cbd438f7287cf91d266c9f51edde1d20ddbfdc880b874e5642b36936d"
ORIGINAL = "05d2219b686024aa86c529929d85f069882c0383578e4ac3916bbdcf994bbcb4"
CAPTURE = "49a6d6b59a6cf5ec13595880c272e3c870a59effab5c90134dfa3e0b36660e25"
MODEL = "ea7e1d0d0d86b1e5d72979c1073666312484ea47f2d55ecfe71eaedbd7f3794d"
SHAPE = "96b68056cd390fd3e10caae6567a123252407897a71ae84c66882ece124c9577"
EMIT = PUB / "quotation.json"
OUT = PUB / "repeated.json"
LOG = HOME / "citations.jsonl.gz"
MARKS = HOME / "quoted.jsonl.gz"


def attest():
    if not __debug__ or (
        sha(PUB / "result.json"),
        sha(grade.RESULT),
        sha(PROMPTS),
        sha(PUB / "ink.json"),
        sha(old.FREEZE),
    ) != (PRIMARY, ORIGINAL, SHAPE, MODEL, CAPTURE):
        raise ValueError("Wrong studies")
    desc = read(old.FREEZE)["inputs"]
    assert read(PROMPTS)["settings"]["fit"] == MODEL
    assert desc == old.settings(desc["panel"], desc["title"], desc["release"])
    assert read(grade.RESULT)["source"] == CAPTURE
    return dict(
        primary=PRIMARY,
        earlier=ORIGINAL,
        prior=CAPTURE,
        phrase=MODEL,
        release=SHAPE,
        inputs=desc,
        program=sha(__file__),
    )


def run():
    started = clock()
    assert not EMIT.exists() and not LOG.exists()
    batch = attest()
    data = batch["inputs"]
    rows = []
    with job(0.68) as gpu:
        assert gpu.world == 1
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        a = old.opened(data["card"], gpu.device)
        try:
            loc = restore(MODEL, device=gpu.device)
            spelling = a.joint.alphabet.spelling
            books = {
                k: old.Book(a, loc, old.restore(data["release"], spelling, mode=k, device=gpu.device))
                for k in old.MODES
            }
            for i, item in enumerate(old.read_inputs(data["panel"])):
                for j, s in enumerate(item["questions"]):
                    t = clock()
                    q = a.see(s)
                    found = old.consult(a, loc, q)
                    assert q.query.view.text == s
                    log = dict(
                        call=found.title.trace(True),
                        title=old.wire(a.joint, found.title.result.visual),
                        literal=found.literal,
                        found=found.page.head if found.page else None,
                        entry=old.digest(found.page.text()) if found.page else None,
                    )
                    times = dict(title=clock() - t)
                    page = spelling.render(found.page.text().encode()) if found.page else None
                    replies = {}
                    for mode, book in books.items():
                        t = clock()
                        reply = book.quote(q.query.folio, page)
                        times[mode] = clock() - t
                        replies[mode] = dict(trace=reply.trace(), wire=old.wire(a.joint, reply.visual))
                    rows.append(
                        dict(
                            i=i,
                            j=j,
                            question=old.wire(a.joint, q.query.folio),
                            log=log,
                            timing=times,
                            replies=replies,
                        )
                    )
                if (i + 1) % 25 == 0:
                    print(i + 1, clock() - started, flush=True)
        finally:
            a.close()
        costs = resources(started)
        assert costs["allocated"] < 17 * 2**30 and not costs["swap"]
    assert batch == attest() and len(rows) == 340
    write(EMIT, dict(inputs=batch, n=len(rows), private=save_rows(LOG, rows), resources=costs))
    print("emitted", sha(EMIT), flush=True)


def summary(pairs):
    result = {}
    for k in ("asked", "used", *old.MODES):

        def success(r):
            return r[k] if k in ("asked", "used") else r["scores"]["automatic"][k]["exact"]

        result[k] = dict(
            single=sum(success(r) for p in pairs for r in p),
            pair=sum(all(success(r) for r in p) for p in pairs),
        )
    return result


def audit(pin):
    t = clock()
    cg = cpu()
    assert pin == sha(EMIT) and not OUT.exists() and not MARKS.exists()
    release = read(EMIT)
    assert release["inputs"] == attest()
    cfg = release["inputs"]["inputs"]
    previous = list(load_rows(grade.SCORES, read(grade.RESULT)["grades"]))
    sealed = read(old.SEAL)
    assert sha(grade.TARGET) == sealed["key"]
    calls = list(load_rows(LOG, release["private"]))
    assert len(calls) == 340 and len(previous) == 170
    answers = read(grade.TARGET)
    inputs = old.read_inputs(cfg["panel"])
    got = []
    a = old.opened(cfg["card"], "cpu")
    try:
        for i, (item, meta, refs, before) in enumerate(
            zip(inputs, sealed["cases"], answers, previous, strict=True)
        ):
            doc, pages = old.observed(a, item, meta)
            truth = grade.gold(a, pages, item, meta, refs)
            pair = []
            for j, (question, v) in enumerate(zip(item["questions"], before, strict=True)):
                row = calls[i * 2 + j]
                assert (i, j) == (v["i"], v["j"]) == (row["i"], row["j"])
                q = a.see(question)
                grade.reopen(a.joint, row["question"], q.query.folio)
                label, _, page = grade.consult(a, "ink", q, row["log"])
                src = a.joint.alphabet.spelling.render(page.text().encode()) if page else None
                scores = {
                    k: grade.score(
                        grade.candidate(a, k, row["replies"][k], src),
                        truth["automatic"][j],
                        refs["answers"][j],
                        False,
                    )
                    for k in old.MODES
                }
                pair.append(
                    dict(
                        i=i,
                        j=j,
                        asked=label == doc.head,
                        used=bool(page and page.head == doc.head),
                        scores=dict(automatic=scores),
                        group=v["group"],
                        language=v["language"],
                    )
                )
            got.append(pair)
    finally:
        a.close()

    def compare(start, end):
        left, right = summary(start), summary(end)
        return dict(pairs=len(start), old=left, new=right)

    strata = {}
    for c in sorted({p[0]["group"] for p in got}):
        strata[c] = compare(*[[p for p in seq if p[0]["group"] == c] for seq in [previous, got]])
    write(
        OUT,
        dict(
            source=pin,
            totals=compare(previous, got),
            strata=strata,
            grades=save_rows(MARKS, got),
            resources=receipt(cg, t),
        ),
    )
    print("retrospective", sha(OUT), summary(got), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "emit":
        run()
    elif len(sys.argv) == 2:
        audit(sys.argv[1])
    else:
        raise SystemExit("emit | SHA256")
