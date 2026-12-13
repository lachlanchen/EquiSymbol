"""Recover every answer coordinate and every rectangle before opening the keys."""

from __future__ import annotations
from collections import Counter, defaultdict
from base64 import b64decode
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile
import math
import sys
import numpy as np

from radial.stream_codec import LIMIT, END, V
from radial.stream_edges import Edges
from radial.stream_selection_base import lexicon
from research import emit_stream_visual_selection as trial
from research import grade_stream_excerpts as excerpts
from research import marks_stream_visual_selection as marks
from research import reserve_stream_visual_selection as sources
from research import cases_stream_visual_selection as pictures
from research.stream_exam_kit import load_rows, save_rows
from research.stream_held import norm
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

OUT = sources.OUT / "result.json"
PRIVATE = sources.HERE / "scores"
ARTICLES = PRIVATE / "articles.jsonl.gz"
TITLES = PRIVATE / "titles.jsonl.gz"
SCRIPT = "research/grade_stream_visual_selection.py"
SEED = 849102
N = 10000
VARIANTS = trial.HEADS
PARENT = trial.CONTROL


def free_valid(codec, r):
    ids = r["ids"]
    assert (
        0 < len(ids) <= 48 and len(r["logps"]) == len(ids) and all(math.isfinite(p) for p in r["logps"])
    )
    assert all(0 <= i < LIMIT for i in ids[:-1]) and 0 <= ids[-1] < V
    event = "eos" if ids[-1] == END else "control" if ids[-1] >= LIMIT else "cap"
    assert event == r["stop"] and (event != "cap" or len(ids) == 48)
    body = [i for i in ids if i < LIMIT]
    try:
        plain = codec.decode(body)
        assert r["valid_utf8"]
    except UnicodeError:
        plain = codec.decode(body, errors="replace")
        assert not r["valid_utf8"]
    assert r["text"] == plain
    return event == "eos" and bool(r["valid_utf8"])


def packet(joint, page, r, wire):
    assert pictures.h(wire) == r["surface"] and page.fingerprint == r["source"]
    edges = b64decode(r["code"], validate=True)
    assert pictures.h(edges) == r["coordinate"]
    addr, corrections = Edges.receive(edges)
    assert corrections == (0, 0) and addr.pack() == edges
    assert r["left"] == addr.left and r["right"] == addr.left + addr.length
    chosen = addr.subset(page)
    raw = pictures.checked(joint, wire)
    assert len(raw) == len(chosen) == r["cells"] and r["stop"] == "edge"
    assert 0 <= r["runner_up"] <= r["probability"] <= 1 and r["probability"] > 0
    assert r["sha256"] == raw.fingerprint == chosen.fingerprint
    assert raw.project() == r["projection"]
    assert r["anonymous"] == [i for i, g in enumerate(raw.cells) if g.text is None]
    for a, b in zip(chosen.cells, raw.cells, strict=True):
        assert (a.width, a.height, a.rgba) == (b.width, b.height, b.rgba)
    return raw


def authenticate(d, rows, codec, joint):
    census = Counter()
    referenced = set()
    with ZipFile(trial.ROOT / "answers.zip") as archive:
        for i, (r, y) in enumerate(zip(d, rows, strict=True)):
            q, p = pictures.case(joint, r)
            src = q if p is None else p
            assert len(q) + (len(p) if p is not None else 0) == r["cells"]
            for arm, x in y["arms"].items():
                census[arm] += 1
                if arm == PARENT:
                    assert not r["title"] and r["view"] == "typed"
                    census["natural"] += int(free_valid(codec, x))
                    continue
                assert arm == x["arm"]
                name = x["surface"] + ".eqg"
                raw = packet(joint, src, x, archive.read(name))
                referenced.add(name)
                census["rectangles"] += len(raw)
                census["open"] += len(x["anonymous"])
            if i and i % 1024 == 0:
                print("packets", i, dict(census), flush=True)
        assert set(archive.namelist()) == referenced and len(archive.namelist()) == len(referenced)
    assert census[PARENT] == 1026 and all(census[k] == len(d) for k in VARIANTS)
    return dict(census, distinct=len(referenced))


def mark(raw, answers, companion, views, alt_views, r, gen):
    """Raw is diagnostic agreement via source coordinates. It is not a recovered spelling."""
    valid = gen if gen is not None else True
    match = valid and raw in answers
    other = valid and raw in companion
    key = norm(raw)
    near = bool(valid and key and key in {norm(s) for s in answers})
    exact = match if gen is not None else r["sha256"] in views
    alias = other if gen is not None else r["sha256"] in alt_views
    assert not match or exact
    return dict(
        exact=bool(exact),
        literal=bool(match),
        normalized=near,
        other=bool(alias),
        collision=bool(exact and not match),
        unencoded=bool(r.get("anonymous", [])),
        valid=bool(valid),
        answer_length=len(raw),
        stop=r["stop"],
    )


def passages(codec, joint, d, rows):
    roster = sources.inputs(pictures.data.SOURCES)
    assert sha(sources.KEY) == read(sources.REPORT)["references"]
    refs = read(sources.KEY)
    face = marks.Face("eval")
    ledger = []
    for page, reference in zip(roster, refs, strict=True):
        sid = page["index"]
        assert reference["index"] == sid
        both = reference["labels"]
        assert len(both) == 2 and all(s in page["context"] for options in both for s in options)
        for j, mode in enumerate(marks.KINDS):
            src = marks.paint(joint, face, page["key"], mode, page["context"])
            targets = [[marks.paint(joint, face, page["key"], mode, s) for s in ll] for ll in both]
            surfaces = [{t.fingerprint for t in group} for group in targets]
            for slot in range(2):
                k = 6 * sid + 2 * j + slot
                r, y = d[k], rows[k]
                assert (r["index"], r["document"], r["pair"], r["view"]) == (k, sid, slot, mode)
                q = page["questions"][slot]
                if mode == "typed":
                    prompt, lost = sources.prior.chat_ids(
                        sources.prior.reading(page["context"], q, page["language"]), codec, "native", 48
                    )
                    assert not lost and prompt == r["prompt"]
                src_marks = [any(joint.known(g) is None for g in t.cells) for t in targets[slot]]
                for arm, o in y["arms"].items():
                    if arm == PARENT:
                        raw = o["text"]
                        ended = free_valid(codec, o)
                    else:
                        assert src.fingerprint == o["source"]
                        raw = page["context"][o["left"] : o["right"]]
                        assert (
                            marks.paint(joint, face, page["key"], mode, raw).fingerprint == o["sha256"]
                        )
                        ended = None
                    status = mark(
                        raw, both[slot], both[1 - slot], surfaces[slot], surfaces[1 - slot], o, ended
                    )
                    ledger.append(
                        dict(
                            index=k,
                            doc=sid,
                            task=page["track"],
                            slot=slot,
                            lang=page["language"],
                            view=mode,
                            arm=arm,
                            needs_ink=all(src_marks),
                            can_use_ink=any(src_marks),
                            same_possible=bool(surfaces[0] & surfaces[1]),
                            **status,
                        )
                    )
    assert len(ledger) == 13338
    return ledger


def titles(d, rows, joint):
    (qs, main), (qa, checks), (repeat, old) = excerpts.verifiable()
    past = read(excerpts.RESULT)
    historical = defaultdict(dict)
    for r in load_rows(excerpts.PRIVATE / "ledger.jsonl.gz", past["grades"]):
        if r["selection"] == "consult":
            assert r["arm"] not in historical[r["question"]]
            historical[r["question"]][r["arm"]] = bool(r["grade"]["title"])
    assert len(historical) == len(qs) + len(qa) + len(repeat) == 2688
    result = []
    for i, (r, y) in enumerate(zip(d[3078:], rows[3078:], strict=True)):
        assert r["pair"] == i and r["title"]
        if i < len(qs):
            q = qs[i]
            target = main[i // 4]
            lang = excerpts.LANGS[q["language"]]
        elif i < len(qs) + len(qa):
            j = i - len(qs)
            q = qa[j]
            target = checks[j // 2]
            lang = q["language"]
        else:
            j = i - len(qs) - len(qa)
            q = repeat[j]
            target = old[j // 4][0]
            lang = excerpts.LANGS[q["language"]]
        page = pictures.case(joint, r)[0]
        head = target["head"]
        assert q["question"] == page.project() and set(historical[i]) == set(excerpts.ARM)
        choices = historical[i].copy()
        answer = joint.alphabet.spelling.render(head.encode())
        for arm, o in y["arms"].items():
            assert not o["anonymous"] and o["projection"] == q["question"][o["left"] : o["right"]]
            choices[arm] = o["sha256"] == answer.fingerprint
            assert choices[arm] == (o["projection"] == head)
        result.append(
            dict(
                index=i,
                doc=r["document"],
                group=r["group"],
                lang=lang,
                present=head in page.project(),
                hits=choices,
            )
        )
    assert len(result) == 2688
    return result


def interval(a, b, draws):
    change = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    assert change.ndim == 1 and change.shape[0] == draws.shape[1]
    lo, hi = np.quantile(change[draws].mean(1), [0.025, 0.975])
    return dict(
        delta=float(change.mean()),
        lower=float(lo),
        upper=float(hi),
        gains=int(sum(change > 0)),
        losses=int(sum(change < 0)),
    )


def comparisons(m):
    first = m["joint"]
    n = len(first)
    assert n
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, size=(N, n))
    both = {k: z.all(1) for k, z in m.items()}
    return {
        k: dict(
            all=interval(both["joint"], both[k], draws),
            accuracy=interval(first.mean(1), v.mean(1), draws),
            up=int((first & ~v).sum()),
            down=int((v & ~first).sum()),
        )
        for k, v in m.items()
        if k != "joint"
    }


def answers_one(group):
    order = sorted({r["doc"] for r in group})
    methods = sorted({r["arm"] for r in group})
    reported = {}
    matrices = {}
    for name in methods:
        t = sorted((r for r in group if r["arm"] == name), key=lambda r: (r["doc"], r["slot"]))
        assert [(r["doc"], r["slot"]) for r in t] == [(a, i) for a in order for i in range(2)]
        flags = {
            k: sum(r[k] for r in t)
            for k in (
                "literal",
                "normalized",
                "other",
                "collision",
                "valid",
                "unencoded",
                "needs_ink",
                "can_use_ink",
                "same_possible",
            )
        }
        z = np.array([r["exact"] for r in t], dtype=bool).reshape(-1, 2)
        matrices[name] = z
        reported[name] = dict(
            questions=len(t),
            exact=int(z.sum()),
            both=int(z.all(1).sum()),
            neither=int((~z.any(1)).sum()),
            exact_needs_ink=sum(r["exact"] and r["needs_ink"] for r in t),
            exact_unencoded=sum(r["exact"] and r["unencoded"] for r in t),
            both_needing_ink=int(
                (z.all(1) & np.array([r["needs_ink"] for r in t]).reshape(-1, 2).all(1)).sum()
            ),
            stops=dict(Counter(r["stop"] for r in t)),
            **flags,
        )
    return dict(articles=len(order), measures=reported, joint_minus=comparisons(matrices))


def answers(table):
    grouped = defaultdict(list)
    for r in table:
        grouped[r["task"], r["lang"], r["view"]].append(r)
    return {
        t: {k: {j: answers_one(grouped[t, k, j]) for j in marks.KINDS} for k in sources.LANGS}
        for t in (sources.FRESH, sources.PREVIOUS)
    }


def by_title(title):
    pack = {}
    for group in sorted({x["group"] for x in title}):
        scope = [r for r in title if r["group"] == group]
        result = {}
        for key in ("all", "en", "zh"):
            seq = sorted(
                [r for r in scope if key == "all" or r["lang"] == key],
                key=lambda x: (x["doc"], x["index"]),
            )
            if not seq:
                continue
            counts = Counter(r["doc"] for r in seq)
            assert len(set(counts.values())) == 1
            m = {
                k: np.array([r["hits"][k] for r in seq], dtype=bool).reshape(len(counts), -1)
                for k in seq[0]["hits"]
            }
            result[key] = dict(
                records=len(counts),
                n=len(seq),
                present=sum(s["present"] for s in seq),
                exact={k: int(z.sum()) for k, z in m.items()},
                all={k: int(z.all(1).sum()) for k, z in m.items()},
                joint_minus=comparisons(m),
            )
        pack[group] = result
    return pack


def main(pin, surface, verifier):
    from research import check_stream_interval_mass as extra

    t = perf_counter()
    cg = cpu()
    if OUT.exists() or PRIVATE.exists():
        raise FileExistsError("Previous grades exist")
    d, ys = trial.verify(pin)
    assert len(extra.verified(pin, surface, verifier)) == len(d)
    codec, joint = lexicon()
    tested = authenticate(d, ys, codec, joint)
    print("verified before opening labels", tested, flush=True)
    records = passages(codec, joint, d, ys)
    title = titles(d, ys, joint)
    metrics = answers(records)
    named = by_title(title)
    required = {
        lang: metrics[sources.FRESH][lang]["mixed"]["joint_minus"]["lexical"]["all"]
        for lang in sources.LANGS
    }
    met = all(
        v["lower"] > 0 and metrics[sources.FRESH][lang]["mixed"]["articles"] >= 32
        for lang, v in required.items()
    )
    with TemporaryDirectory(dir=sources.HERE) as folder:
        home = Path(folder)
        checks = {
            p.name: save_rows(home / p.name, rows) for p, rows in [(ARTICLES, records), (TITLES, title)]
        }
        assert sha(trial.FREEZE) == pin
        home.rename(PRIVATE)
    report = dict(
        freeze=pin,
        secondary=dict(decisions=surface, exhaustive=verifier),
        verified=tested,
        scorer=sha(SCRIPT),
        results=metrics,
        title=named,
        condition=required,
        primary_met=met,
        files=checks,
        bootstrap=dict(seed=SEED, draws=N),
        runtime=receipt(cg, t),
    )
    write(OUT, report)
    print("sealed", sha(OUT), met, required, report["runtime"])


if __name__ == "__main__":
    main(*sys.argv[1:])
