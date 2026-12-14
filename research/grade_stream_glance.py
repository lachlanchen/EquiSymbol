"""Authenticate candidate replies and recount every legal logit before opening labels."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import struct
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from radial.stream_folio import Folio, Glyph
from radial.stream_edges import Edges
from radial.stream_shaping import Shaper
from research import emit_stream_glance as run
from research import grade_stream_page_quotation as primary
from research import grade_stream_shaped as scripts
from research import score_stream_written_transfer as transfer
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

RESULT = run.extra.PUBLIC / "result.json"
LEDGER = run.extra.PUBLIC / "scores.jsonl.gz"
SEED = 821441
REPS = 10_000
BOUND = (
    "research/grade_stream_glance.py",
    "research/grade_stream_page_quotation.py",
    "research/grade_stream_shaped.py",
    "research/grade_stream_image_pointer.py",
    "research/grade_stream_visual_selection.py",
    "research/score_stream_written_transfer.py",
    "research/grade_stream_attention_transfer.py",
)
PAIR = ("pages", "pages-erased")


def picture(data):
    (size,) = struct.unpack_from("<I", data)
    at = 4
    cells = []
    if not 0 < size <= 96:
        raise ValueError("Bad length")
    for j in range(size):
        w, h = struct.unpack_from("<II", data, at)
        at += 8
        cells.append(Glyph(w, h, data[at : at + 4 * w * h]))
        at += 4 * w * h
    if at != len(data):
        raise ValueError("Incomplete or extra bytes")
    return Folio(tuple(cells))


def check(archive, source, x, files, row):
    arm = x["arm"]
    raw = archive.read(x["rgba"])
    assert sha256(raw).hexdigest() == x["rgba"] and x["stop"] == "edge"
    selected = run.transfer.readback(source, x)
    assert picture(raw) == selected and selected.fingerprint == x["sha256"]
    assert x["left"] == x["start"] and x["left"] + len(selected) == x["right"]
    assert x["anonymous"] == list(range(x["length"]))
    assert run.b64encode(Edges(x["left"], x["length"]).pack()).decode() == x["edges"]
    raw = files[arm].read(4 * primary.W * len(source))
    assert sha256(raw).hexdigest() == row["scores"][arm]
    assert all(0 <= x[k] <= 1.00003 for k in ("probability", "runner_up"))
    return primary.verify_score(raw, len(source), x)


def verify(data, info, joint):
    it = iter(data)
    grouped = {}
    counts = Counter()
    used = set()
    drift = 0.0
    ties = cells = 0
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(run.NEW / "answers.zip"))
        files = {a: stack.enter_context((run.NEW / (a + ".logits")).open("rb")) for a in run.NAMES}
        for section in run.SECTIONS:
            rows = []
            for addr, q, p in run.roster(section, joint):
                row = next(it)
                assert row == addr | dict(arms=row["arms"], scores=row["scores"])
                required = set(run.scheduled(row))
                assert required == set(row["scores"]) == set(row["arms"])
                for arm, x in row["arms"].items():
                    assert x["arm"] == arm
                    legal, equal, d = check(archive, p, x, files, row)
                    drift = max(drift, d)
                    counts[arm] += 1
                    counts["legal"] += legal
                    counts["actions"] += 1
                    ties += int(equal > 1)
                    cells += x["length"]
                    used.add(x["rgba"])
                counts[section] += 1
                rows.append(row)
            grouped[section] = rows
            print("verified", section, cells, drift, flush=True)
        assert next(it, None) is None and all(not f.read(1) for f in files.values())
        assert set(archive.namelist()) == used and len(archive.namelist()) == len(used) == info["unique"]
        assert info["counts"] == counts
    return grouped, dict(**counts, cells=cells, drift=drift, tied=ties)


def original(rows, joint):
    assert sha(primary.OUT) == run.PRIMARY
    old = load_rows(primary.LEDGER, read(primary.OUT)["ledger"])
    for item, ref in zip(primary.apply(rows, joint), old, strict=True):
        assert all(item[k] == ref[k] for k in ("index", "doc", "slot", "lang", "view"))
        cols = item["arms"]
        for key in PAIR:
            if key in ref["arms"]:
                cols[key] = ref["arms"][key]
        keep = [arm for arm in (*run.NAMES, "fast", "random") if arm in cols or arm in ref["arms"]]
        yield dict(
            index=item["index"],
            doc=item["doc"],
            lang=item["lang"],
            view=item["view"],
            slot=item["slot"],
            arms={name: (cols if name in cols else ref["arms"])[name] for name in keep},
        )


def fresh(rows):
    extra = run.extra
    assert sha(extra.RESPONSE) == read(extra.REPORT)["references"] and sha(extra.REPORT) == run.FRESH
    entries = read(extra.RESPONSE)
    painter = Shaper()
    for row in rows:
        key = entries[row["uid"]]
        assert key["index"] == row["uid"] and key["panel"] == "current"
        assert key["q_pixels"] == row["q_pixels"] and key["p_pixels"] == row["p_pixels"]
        p = painter(key["text"])
        assert list(p.offsets) == key["offsets"] and p.fingerprint == row["p_pixels"]
        spans = []
        ok = set()
        for term, addresses in key["answers"].items():
            assert addresses == scripts.data.occurrences(p, term)
            for i, j in addresses:
                ok.add(p.cells.take(range(i, j)).fingerprint)
                spans.append((i, j))
        assert spans
        grades = {}
        for arm, v in row["arms"].items():
            i, j = v["left"], v["right"]
            shown = p.cells.take(range(i, j))
            assert shown.fingerprint == v["sha256"]
            answer = p.recover(i, shown)
            literal = answer in key["answers"]
            assert literal == ((i, j) in spans) and (not literal or v["sha256"] in ok)
            grades[arm] = dict(
                exact=literal,
                literal=literal,
                collision=not literal and v["sha256"] in ok,
                normalized=scripts.data.norm(answer) in {scripts.data.norm(w) for w in key["answers"]},
                left=i,
                answer_length=j - i,
                sha256=v["sha256"],
            )
        yield dict(index=row["index"], lang=key["language"], doc=key["group"], slot=0, arms=grades)


def additional(rows):
    assert sha(scripts.RESULT) == run.SCRIPTS
    memo = read(scripts.RESULT)
    old = iter(load_rows(scripts.LEDGER, memo["ledger"]))
    sources = scripts.images.selected(memo["roster"])
    assert sha(scripts.data.SOLUTIONS) == read(scripts.data.CANDIDATES)["references"]
    bank = read(scripts.data.SOLUTIONS)
    shaper = Shaper()
    assert len(rows) == 2 * len(sources)
    for i, entry in enumerate(sources):
        proof = scripts.labels(shaper, entry, bank[entry["rank"]])
        for slot, q in enumerate(entry["queries"]):
            row = rows[2 * i + slot]
            ref = next(old)
            assert ref["doc"] == i and ref["slot"] == slot and ref["rank"] == entry["rank"]
            assert row["q_pixels"] == q["ink"] and row["p_pixels"] == entry["ink"]
            marks = {a: scripts.mark(proof, slot, x) for a, x in row["arms"].items()}
            for a in PAIR:
                marks[a] = ref["arms"][a]
            yield dict(index=row["index"], lang=entry["language"], doc=i, slot=slot, arms=marks)
    assert next(old, None) is None


def inserted(rows, joint):
    study = transfer.study
    requests, manifest = study.requests(run.RESERVED)
    assert sha(study.KEY) == manifest["key"]
    prior = iter(run.transfer.authenticated(run.CONTROLS)["pages"])
    replies = iter(rows)
    for req, key, addr in zip(requests, read(study.KEY), manifest["cases"], strict=True):
        assert req["rank"] == key["rank"] == addr["rank"]
        assert study.spans(req, key) == (req["chunks"], key["slot"])
        pictures = study.marks(joint, req["article"], req["digests"])
        assert all(joint.known(g) is None for g in pictures)
        for (side, mode, erase), q, p in study.trials(joint, req):
            uid = f"{req['rank']}/{side}/{mode}/{erase}"
            old, row = next(prior), next(replies)
            assert uid == old["uid"] == row["uid"]
            assert [q.fingerprint, p.fingerprint] == [row["q_pixels"], row["p_pixels"]]
            size = len(q) + len(p)
            slot = key["slot"][side] ^ int(mode == "exchange")
            grades = {}
            for arm in run.ACTIONS:
                v = old if arm == "pages" else dict(output=row["arms"].get(arm), n=size)
                out = transfer.selected(p, v, size, joint.known)
                if mode == "original":
                    score = transfer.score_text(
                        out, key["answers"][side], req["context"], addr["language"], selector=True
                    )
                else:
                    score = transfer.score_image(out, pictures[slot], pictures[1 - slot], selector=True)
                assert score["supported"] == int(size <= 960)
                grades[arm] = score | dict(sha256=out["hash"])
            yield dict(
                index=row["index"],
                doc=req["rank"],
                slot=side,
                lang=addr["language"],
                view=mode,
                track=addr["track"],
                blank=erase,
                arms=grades,
                supported=size <= 960,
            )
    assert next(replies, None) is None and next(prior, None) is None


def summarize(rows, width, *, reps=REPS, seed=SEED):
    n = len(rows) // width
    if n == 0:
        return {"articles": 0, "questions": 0}
    assert n * width == len(rows) and len({row["doc"] for row in rows}) == n
    names = list(rows[0]["arms"])
    for i, row in enumerate(rows):
        assert (
            row["doc"] == rows[i - i % width]["doc"]
            and row["slot"] == i % width
            and set(row["arms"]) == set(names)
        )
    observations = {}
    results = {}
    for name in names:
        cells = [r["arms"][name] for r in rows]
        y = np.asarray([x["exact"] for x in cells], np.int16).reshape(n, width)
        assert np.isin(y, [0, 1]).all()
        observations[name] = y
        basic = dict(
            correct=int(y.sum()),
            both=int(y.all(1).sum()) if width > 1 else None,
            zero=int((~y.any(1)).sum()),
        )
        for field in ("literal", "collision", "other", "normalized", "foil", "has_wanted", "has_foil"):
            if field in cells[0]:
                basic[field] = sum(int(v[field]) for v in cells)
        if "f1" in cells[0]:
            basic["mean_f1"] = float(np.mean([v["f1"] for v in cells]))
        if all("supported" in x for x in cells):
            ok = np.asarray([v["supported"] for v in cells], bool).reshape(n, width)
            assert not y[~ok].any()
            basic["supported"] = int(ok.sum())
            basic["both_supported"] = int(ok.all(1).sum())
        results[name] = basic
    compare = [
        (arm, base)
        for arm in run.ARMS
        if arm in names
        for base in ("pages", arm + "-erased")
        if base in names
    ]
    if "pages-erased" in names:
        compare.append(("pages", "pages-erased"))
    compare.extend(
        [("shift", ref) for ref in ("wide", "fixed", "fresh", "fast", "random") if ref in names]
    )
    # All comparisons on an article set share the same draws.
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(reps, n))

    def interval(diff, m):
        raw = diff[idx].sum(1, dtype=np.int32)
        lower, upper = (np.quantile(raw, [0.025, 0.975]) / (n * m)).tolist()
        return dict(
            gained=int(diff.clip(min=0).sum()),
            lost=int((-diff).clip(min=0).sum()),
            change=float(diff.mean() / m),
            lower=lower,
            upper=upper,
        )

    contrasts = {}
    for target, control in compare:
        x, y = observations[target], observations[control]
        one = interval((x - y).sum(1, dtype=np.int16), width)
        one.update(gained=int((x > y).sum()), lost=int((x < y).sum()))
        two = interval(x.min(1) - y.min(1), 1) if width > 1 else None
        changed = sum(r["arms"][target]["sha256"] != r["arms"][control]["sha256"] for r in rows)
        contrasts[target + "/" + control] = dict(single=one, paired=two, changed=changed)
    return dict(articles=n, questions=len(rows), scores=results, comparisons=contrasts)


def means(rows):
    return {
        name: summarize([r for r in rows if r["lang"] == name], 2)
        for name in sorted({r["lang"] for r in rows})
    }


def transfer_tables(rows):
    settings = {}
    for lang in ("all", *run.extra.LANG):
        local = [r for r in rows if lang == "all" or r["lang"] == lang]
        settings[lang] = {}
        for mode in run.transfer.study.TILES:
            branch = [r for r in local if r["view"] == mode]
            healthy = [r for r in branch if not r["blank"]]
            blanks = [r for r in branch if r["blank"]]
            merged = []
            for a, b in zip(healthy, blanks, strict=True):
                assert (
                    a["slot"] == b["slot"] and a["doc"] == b["doc"] and a["supported"] == b["supported"]
                )
                merged.append(
                    a | dict(arms=a["arms"] | {k + "-erased": v for k, v in b["arms"].items()})
                )
            settings[lang][mode] = summarize(merged, 2)
        a, b = (
            [r for r in local if r["view"] == v and not r["blank"]] for v in ("pictures", "exchange")
        )
        paired = []
        for x, y in zip(a, b, strict=True):
            assert x["slot"] == y["slot"] and x["doc"] == y["doc"]
            paired.append(
                x
                | dict(
                    arms={
                        k: dict(
                            exact=int(x["arms"][k]["exact"] and y["arms"][k]["exact"]),
                            supported=int(x["supported"] and y["supported"]),
                            sha256=(x["arms"][k]["sha256"], y["arms"][k]["sha256"]),
                        )
                        for k in run.ACTIONS
                    }
                )
            )
        settings[lang]["both_placements"] = summarize(paired, 2)
    return settings


def keys(a, b, arm):
    pieces = {}
    for lang in run.extra.LANG:
        p = a["mixed"][lang]["comparisons"]
        f = b[lang]["comparisons"]
        pieces[lang] = dict(
            primary=p[arm + "/pages"]["single"]["lower"] > -0.03,
            both=p[arm + "/pages"]["paired"]["lower"] > -0.05,
            erasure=p[arm + "/" + arm + "-erased"]["single"]["lower"] > 0,
            size=b[lang]["articles"] >= 100,
            independent=f[arm + "/pages"]["single"]["lower"] > -0.03,
            independent_erasure=f[arm + "/" + arm + "-erased"]["single"]["lower"] > 0,
        )
    return dict(checks=pieces, quality=all(all(v.values()) for v in pieces.values()))


def analysis(grades):
    prior = {
        name: means([r for r in grades["primary"] if r["view"] == name])
        for name in ("mixed", "typed", "print")
    }
    new = {
        lang: summarize([r for r in grades["new"] if r["lang"] == lang], 1) for lang in run.extra.LANG
    }
    return dict(
        primary=prior,
        new=new,
        additional=means(grades["additional"]),
        transfer=transfer_tables(grades["transfer"]),
        decision=keys(prior, new, "shift"),
        secondary={arm: keys(prior, new, arm) for arm in run.ARMS[1:]},
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    if RESULT.exists() or LEDGER.exists():
        raise ValueError("Sealed")
    data, manifest = run.authenticated(pin)
    _, joint = run.lexicon()
    collected, check = verify(data, manifest, joint)
    assert sha(run.FREEZE) == pin
    grades = {}
    for name, fn in zip(
        run.SECTIONS,
        (lambda rows: original(rows, joint), fresh, additional, lambda rows: inserted(rows, joint)),
        strict=True,
    ):
        grades[name] = list(fn(collected[name]))
        assert len(grades[name]) == len(collected[name])
        print(name, len(grades[name]), flush=True)
    tables = analysis(grades)
    cost = receipt(cg, t)
    assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0
    log = save_rows(LEDGER, (r | dict(section=key) for key, values in grades.items() for r in values))
    write(
        RESULT,
        dict(
            evidence=log,
            freeze=pin,
            code={p: sha(p) for p in BOUND},
            verified=check,
            seed=SEED,
            draws=REPS,
            measurements=tables,
            cost=receipt(cg, t),
        ),
    )
    print(sha(RESULT), tables["decision"], receipt(cg, t), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
