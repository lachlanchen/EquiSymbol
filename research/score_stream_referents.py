"""Close every case before checking the selected source span or spelling and the free answer."""

from __future__ import annotations

from collections import Counter
import sys
import time
import numpy as np
import orjson

from radial.stream_indication import reading
from radial.stream_spot import Span
from research import emit_stream_deictic as flow
from research import grade_stream_question_transfer as old
from research import stream_referents as src
from research import stream_transfer_books as old_train
from research import profile_stream_transfer as writer
from research.stream_referents import PUB, HOME, h, sha, read, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

ORIGINAL = "7e5844d399af1d435bd7f002e7cdce1405c3cddf00e973897e121431f8dee850"
SCORES = HOME / "grade.jsonl.gz"
REPORT = PUB / "measurements.json"
HISTORY = PUB / "exposure.json"
ref = old.ref


def code():
    return {
        p: sha(p)
        for p in (
            "research/score_stream_referents.py",
            "research/grade_stream_question_transfer.py",
            "research/grade_stream_spot.py",
            "research/grade_stream_illustrated.py",
            "research/grade_stream_history.py",
            "research/grade_stream_entry_pairs.py",
            "research/profile_stream_transfer.py",
            "research/stream_transfer_books.py",
        )
    }


def close(pin):
    if not pin or not __debug__ or sha(flow.FREEZE) != pin:
        raise RuntimeError("External joint release hash required")
    report = read(flow.FREEZE)
    m = report["meta"]
    assert flow.authority(m["fit"]) == m and flow.bind(m) == report["identity"]
    owners = Counter()
    generation = Counter()
    for (task, u, prior), mark in zip(flow.cases(), report["files"], strict=True):
        obs, owner = flow.recover(report["identity"], task, prior, mark)
        owners[owner] += 1
        generation[task["task"]] += sum("reply" in entry for entry in obs["results"].values())
    assert len(report["files"]) == 1650 + read(src.RESERVE)["n"] and dict(owners) == report["owners"]
    assert dict(generation) == report["written"]
    assert sha(old.RESULT) == ORIGINAL and read(old.RESULT)["freeze"] == flow.OLD
    return report


def original_exposure(entries, requests):
    # Distinguish partition labels from actual prior examples.
    earlier = read(old_train.FIT)
    assert sha(old_train.FIT) == flow.TRANSFER
    old_train.verify(earlier["data"])
    with np.load(old_train.DIR / "palette.npz") as file:
        alpha = list(map(chr, file["chars"]))
    glob = Counter()
    for part in ("fit", "student"):
        with np.load(old_train.DIR / (part + ".npz")) as f:
            cell, idx, valid = f["cells"], f["row"], f["valid"]
        found = valid[idx[:, 3]]
        singles = idx[:, 0] + found[:, 0]
        ids, counts = np.unique(cell[singles[found[:, 0] == found[:, 1]]], return_counts=True)
        glob.update({alpha[i]: int(ct) for i, ct in zip(ids, counts, strict=True)})
    prior = [dict(part=e["prior"], student=glob[e["raw"]["c"]] > 0) for e in entries]
    assert sha(writer.REGISTER) == writer.LOCK
    report = {}
    for part in ("fit", "dev"):
        groups = set()
        names = set()
        photos = set()
        questions = set()
        both = set()
        file = writer.HOME.parent / "exercises" / f"{part}.jsonl"
        assert sha(file) == read(writer.REGISTER)["archive"][file.name]
        with file.open("rb") as f:
            for line in f:
                x = orjson.loads(line)
                groups.add(x["group"])
                names.add(x["head"])
                questions.add(h(x["question"]))
                source = tuple(i[1] for i in x["images"])
                photos.update(source)
                both.add(source)
        total = Counter()
        for item, obs in zip(entries, prior, strict=True):
            hit = dict(
                head=item["raw"]["c"] in names,
                group=item["family"] in groups,
                photos=sum(im in photos for im in item["targets"]),
                both=all(t in photos for t in item["targets"]),
                ordered=tuple(item["targets"]) in both,
                swapped=tuple(item["targets"][::-1]) in both,
            )
            total.update(hit)
            obs[part] = hit
        total.update(
            dict(
                exact_text=sum(
                    h("".join(row["pieces"])) in questions
                    for row, idx in requests
                    if all(isinstance(p, str) for p in row["pieces"])
                )
            )
        )
        report[part] = dict(file=sha(file), **total)
    return prior, dict(
        older_selector_titles=sum(x["student"] for x in prior),
        earlier_partition=Counter(x["part"] for x in prior),
        writer=report,
        by_partition={
            v: dict(
                groups=sum(x["fit"]["group"] for x in prior if x["part"] == v),
                student=sum(x["student"] for x in prior if x["part"] == v),
            )
            for v in ("fit", "dev")
        },
    )


def projected_rows():
    assert sha(src.ANSWERS) == read(src.RESERVE)["answers"]
    gold = read(src.ANSWERS)
    entries = gold["entries"]
    requests = list(src.questions(entries))
    assert [idx for _, idx in requests] == gold["keys"]
    for (r, _), item in zip(requests, read(src.SOURCE)["questions"], strict=True):
        assert item["pieces"] == r["pieces"]
    return entries, requests


def contrast(a, q, tag, detail, expected_picture, which):
    b = detail["call"]
    selected = b["selected"]
    assert selected["field"] == "question" and not q.question
    i, j = selected["begin"], selected["end"]
    assert 0 <= i < j <= len(q.query.folio)
    assert 0.0 <= selected["next_probability"] <= selected["probability"] <= 1.000001
    out = q.query.folio.take(range(i, j))
    item = Span("question", i, j, out, selected["probability"], selected["next_probability"])
    assert item.receipt() == selected
    assert (b["raw"], b["reading"]) == reading(a.joint, item, q.query)
    _, proof = a.joint.transfer(out)
    assert ref.same_json(proof, b["carrier"])
    restored = ref.reopen(a.joint, detail["title"], out)
    hit = len(restored) == 1 and restored.cells[0].digest == expected_picture
    assert hit == ((i, j) == (which, which + 1))
    assert tag["task"] in flow.STREAM
    return dict(span=hit, single=len(out) == 1, unread=b["raw"] is None), dict(
        output=out.fingerprint, start=i, end=j
    )


def literal(a, name, q, z):
    return ref.consult(a, {"student": "ink", "spell": "spell"}.get(name, "deictic"), q, z)


def score(a, item, u, m, old_x, new_x, truth, earlier, expected, examples, prior):
    group = item["phase"]
    task = item["task"]
    idx = item["i"]
    query = flow.intake(a, item, u)
    assert ref.same_json(new_x["source"], ref.capture(query))
    visuals = [query.query.folio] + ([query.seen.folio] if query.question is not None else [])
    for raw, im in zip(new_x["streams"], visuals, strict=True):
        ref.reopen(a.joint, raw, im)
    out = dict(item=item, rows={}, detail={})
    gold = None
    if group == flow.FIRST:
        meta = m["cases"][idx]
        answer = truth["words"][idx]
        wanted, gold = old.answer_key(a, meta, u["body"], answer, m, truth)
        out.update(
            id=meta["ordinal"],
            cluster=meta.get("pair", meta["ordinal"]),
            part=meta.get("cohort"),
            lang=meta["language"],
        )
        assert ref.same_json(old_x["source"], new_x["source"])
    else:
        tag, i = expected[idx]
        subject = examples[i]
        pair = tag["pair"]
        assert i // 2 == pair and tag["task"] == task
        answer = subject["raw"]["c"]
        pieces = tag["pieces"]
        out.update(
            id=i,
            cluster=pair,
            lang=("en", "zh")[tag["z"]],
            flip=tag.get("flip"),
            reverse=tag.get("reverse"),
            slot=tag.get("referent"),
            prior=prior[i],
        )
        if task in flow.STREAM:
            select = 1 + 2 * tag["referent"] if task == "ink" else 1
            picture = src.resolve(pieces[select], examples)
            assert int(pieces[select]) // 2 == i
            loc = sum(len(p) if isinstance(p, str) else 1 for p in pieces[:select])
            assert query.query.folio.cells[loc].digest == picture
            out.update(wanted=picture, index=loc)
            for name, z in new_x["results"].items():
                assert z["call"]["representation"] == ("ink" if name == "student" else "deictic")
                marks, detail = contrast(a, query, tag, z, picture, loc)
                out["rows"][name] = marks
                out["detail"][name] = detail
            return out
        targets = ref.get_page(
            a,
            dict(id=subject["id"], group=subject["family"], reverse=tag.get("reverse", False)),
            dict(id=subject["id"], head=answer),
            subject,
        )
        wanted = targets[0]
        if task == "stages":
            gold = targets
        else:
            assert task == "name" and pieces[1 + 2 * tag["referent"]] == answer
            offset = len("".join(pieces[: 1 + 2 * tag["referent"]]))
            out["index"] = offset
    out.update(key=answer)
    for name, chosen in new_x["results"].items():
        cached = "archive" in chosen
        z = old_x["results"][name] if cached else chosen
        word, method, page = literal(a, name, query, z)
        hit = dict(
            title=word == answer,
            entry=bool(page and wanted and page.head == wanted.head),
            returned=page is not None,
        )
        diag = dict(
            literal=word,
            method=method,
            visible=z["found"],
            over=bool(word and answer in word and word != answer),
        )
        if task == "name" and name != "spell":
            pos = z["call"]["selected"]
            hit["span"] = bool(
                pos["field"] == "question" and pos["begin"] == offset and pos["end"] == offset + 1
            )
            assert not hit["span"] or hit["title"]
        if task in flow.WRITE:
            if cached:
                record = old_x["results"][z["reuse"]] if "reuse" in z else z
            else:
                record = flow.answer(new_x, old_x, z["reuse"]) if "reuse" in z else z
            response = record["reply"]
            physical = ref.reply(a, query, page, response)
            diag.update(
                stop=physical.stop, output=physical.visual.fingerprint, positions=len(physical.visual)
            )
            if gold:
                measures = ref.earned(word, page, physical, *gold, a.joint.alphabet.words)
                assert all(measures[k] == hit[k] for k in ("title", "entry"))
                hit.update({k: bool(measures[k]) for k in ref.METRICS})
            else:
                from research.grade_stream_illustrated import citations

                # No order, Mandarin or two-picture requirement on two-name questions.
                hit.update(
                    ended=physical.stop == "eos",
                    valid=physical.valid_utf8,
                    name=answer in (physical.raw or ""),
                    cited=bool(hit["entry"] and citations(wanted, physical.raw or "")),
                )
        if cached:
            assert earlier[idx]["scores"][name] == hit
        out["rows"][name] = hit
        out["detail"][name] = diag
    return out


def main(pin):
    started = time.perf_counter()
    cg = cpu()
    assert not REPORT.exists() and not SCORES.exists()
    cfg = close(pin)
    print("all requests sealed", len(cfg["files"]), flush=True)
    entries, requests = projected_rows()
    exposure, groups = original_exposure(entries, requests)
    m = read(old.PANEL)
    assert sha(old.TRUTH) == m["truth"]
    key = read(old.TRUTH)
    earlier = list(flow.load_rows(old.SCORES, read(old.RESULT)["scores"]))
    assert len(earlier) == 1650
    runtime = cfg["meta"]["settings"]
    a, _ = ref.Model.load(ref.DEPLOY, device="cpu", expected=runtime["writer"]["parent"]["card"])
    outcomes = []
    original = a.model.shelf
    try:
        with flow.history.reader("test", pictures=False) as alt:
            shelves = {"fit": original, "test": alt}
            assert {k: x.identity for k, x in shelves.items()} == runtime["indices"]
            for (item, u, baseline), mark in zip(flow.cases(), cfg["files"], strict=True):
                observations, _ = flow.recover(cfg["identity"], item, baseline, mark)
                a.model.shelf = shelves[item["index"]]
                outcomes.append(
                    score(
                        a, item, u, m, baseline, observations, key, earlier, requests, entries, exposure
                    )
                )
                if len(outcomes) % 200 == 0:
                    print(len(outcomes), round(time.perf_counter() - started, 1), flush=True)
    finally:
        a.model.shelf = original
        a.close()
    assert sha(flow.FREEZE) == pin
    write(HISTORY, groups)
    digest = save_rows(SCORES, outcomes)
    write(
        REPORT,
        dict(
            freeze=pin,
            prior=ORIGINAL,
            exposure=sha(HISTORY),
            code=code(),
            n=len(outcomes),
            scores=digest,
            result=Counter(x["item"]["task"] for x in outcomes),
            cost=receipt(cg, started),
        ),
    )
    print(sha(REPORT), digest, groups, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
