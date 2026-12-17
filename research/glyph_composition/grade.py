"""Check every delivered response against its source before consulting the key."""

from __future__ import annotations
from contextlib import ExitStack
from dataclasses import replace
from functools import lru_cache
import sys
import numpy as np
import orjson
from time import perf_counter

from radial.stream_edition import portfolio
from research import grade_stream_dialogue as judge, score_stream_written_illustrations as previous
from research import read_stream_renderings as reader
from research.visual_subjects import assess as baseline
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from . import source as d, articles as art, produce as gen, cover

BASELINE = "7748cd92a7f27a395ef0844c2d78c0400eaecf91a0ccc1f3cf1e65af5c1d369a"
OUT = d.OUT / "grading.json"
TABLE = d.HOME / "verified.jsonl.gz"
PROBES = ("en", "zh")


def anchors(pin):
    spec = gen.certified(pin)
    if (
        sha(baseline.RESULT) != BASELINE
        or read(baseline.RESULT)["freeze"] != art.PRIOR
        or sha(baseline.GRADES) != read(baseline.RESULT)["ledger"]
    ):
        raise ValueError("Old title comparison or its grade ledger changed")
    code = [
        d.CODE / "grade.py",
        d.CODE / "cover.py",
        "research/read_stream_renderings.py",
        "research/read_stream_written_answers.py",
        "research/score_stream_written_illustrations.py",
        "research/visual_subjects/assess.py",
        "research/grade_stream_dialogue.py",
        "research/grade_stream_illustrated.py",
        "research/grade_stream_history.py",
        "radial/stream_written_page.py",
    ]
    return dict(
        freeze=pin,
        earlier=BASELINE,
        files=spec["hash"],
        interpreter=read(reader.plan.PUBLIC.parent / "fit.json")["replay"],
        code={str(k): sha(k) for k in code},
    )


def previous_answers():
    meta = read(baseline.RESULT)
    old = list(load_rows(baseline.GRADES, meta["ledger"]))
    visits = list(load_rows(art.old.VISITS, read(art.old.FREEZE)["visits"]))
    assert len(old) == len(visits) == 1024
    assert sum(x["grades"]["query"]["main"] for x in old) == 417
    assert sum(x["grades"]["given"]["main"] for x in old) == 477
    return old, visits, judge.sources()


def interpretations(src, inputs):
    """Reconstruct every original book and photograph in the reserved sample."""
    data = art.new
    info = data.checked(art.FRESH)
    assert info["qualified"]
    index = np.load(art.mix.books.HOME / "index.npy", allow_pickle=False)
    wanted = set(map(int, index[index["task"] < 5]["row"]))
    heads = set()
    groups = set()
    with data.panel.PRIOR.open("rb") as src_lines:
        for i, line in enumerate(src_lines):
            if i in wanted:
                article = orjson.loads(line)
                heads.add(article["head"])
                groups.add(article["group"])
                wanted.remove(i)
    assert not wanted
    out = []
    with ExitStack() as stack:
        store = stack.enter_context(data.stream_shelf.reader())
        shelves = {k: data.prior.Edition(k, store, stack) for k in data.SPLITS}
        refs = load_rows(data.KEY, info["labels"])
        for doc, k, noted in zip(data.requests(art.FRESH), refs, info["cases"], strict=True):
            assert data.prior.project(doc, k) == noted
            base = store.lookup(k["head"])
            assert base.head == k["head"] and base.group == k["family"]
            page = replace(base, pictures=tuple(k["items"]))
            assert data.prior.h(base.text()) == k["record"]
            tone, origin, _ = data.panel.edition.references(page)
            assert (tone.text, origin.quote()) == (k["pronunciation"], k["statement"])
            drawings = data.panel.views(shelves[k["split"]], portfolio(page))
            assert k["images"] == [v.digest for v in drawings]
            assert k["planes"] == list(map(data.panel.plane, drawings))
            assert doc == data.pages.render(
                src, shelves[k["split"]], page, k["order"], k["split"], k["ordinal"]
            )
            assert k["fit"] == (k["family"] in groups)
            out.append((dict(k, exact_head=k["head"] in heads), page, origin))
    assert len(out) * 8 == inputs["inputs"]["new"]["rows"]
    return out


def dictionary_labels():
    meta = art.mix.checked(art.GENERAL)
    return load_rows(art.mix.KEY, meta["labels"])


def reference_table(joint, req, output, expected, palette):
    row = next(expected)
    assert req.number == row["ordinal"]
    target = art.unpack(joint, row["wire"], row["ink"])
    assert len(target) == row["length"]
    allowed = cover.possible(req.source.cells, palette, target.cells)
    checks = {}
    for key, x in output.items():
        equal = x.ink == target
        hit = equal and x.stop == "eos"
        assert equal == (x.ink.fingerprint == target.fingerprint)
        assert not hit or allowed["expressible"]
        checks[key] = dict(
            exact=hit,
            pixels=equal,
            ended=x.stop == "eos",
            stop=x.stop,
            steps=len(x.actions),
            size=len(x.ink),
            hash=x.ink.fingerprint,
        )
    return dict(
        family=row["group"],
        task=row["kind"],
        books=row["books"],
        overlap=row["match"],
        coverage=allowed,
        characters=len(target),
        grades=checks,
    )


def grade_images(req, answers, info, old):
    slot = req.number // 4
    language, reverse = divmod(req.number % 4, 2)
    title = None
    prior = None
    if req.kind == "new":
        label = info[slot]
        group, layout, idx = label[0]["split"], req.layout, label[0]["ordinal"]
    else:
        earlier, visits, keys = old
        label = keys[slot]
        group, layout, idx = "previous", "intact", slot
        decision = earlier[req.number]
        assert (decision["uid"], decision["family"], decision["language"], int(decision["reverse"])) == (
            req.number,
            slot,
            PROBES[language],
            reverse,
        )
        if req.layout == "opened":
            v = visits[req.number]
            assert v["question"] == req.question.fingerprint and v["uid"] == str(req.number)
            assert v["visit"].get("source") == req.key()["article"]
            title = previous.visit_info(v["visit"])
            prior = decision["grades"]["query"]
        else:
            assert req.layout == "given"
            prior = decision["grades"]["given"]
    spec = label[0]
    q = dict(index=idx, language=language, reverse=reverse)
    head = spec["head"]
    grades = {}
    for name, pixels in answers.items():
        values = judge.score("native", layout, q, label, pixels, title)
        initial = bool(pixels["valid"] and (pixels["raw"] or "").startswith(head))
        values.update(
            initial=initial,
            strict=bool(initial and values["main"]),
            ordered=pixels["images"] == judge.correct(q, layout, spec["images"], spec["order"]),
            stop=pixels["stop"],
            size=pixels["cells"],
            hash=pixels["hash"],
        )
        if req.article is None:
            assert not values["main"] and not values["entry"] and not values["ended"]
        grades[name] = values
    if prior is not None:
        grades["guided"] = prior
        assert prior["entry"] == grades["combined"]["entry"]
    return dict(
        family=slot,
        split=group,
        index=idx,
        language=PROBES[language],
        reverse=bool(reverse),
        training_titles=spec.get("exact_head"),
        training_groups=spec.get("fit"),
        new_pictures=spec.get("new"),
        grades=grades,
    )


def scored(spec):
    src = art.plan.Sources()
    raw, large = [
        load_rows(gen.paths(k)[1], f) for k, f in zip(("primary", "earlier"), spec["files"], strict=True)
    ]
    frozen = reader.pen.visual.Interpreter.load(spec["interpreter"])
    names = lru_cache(maxsize=16384)(src.joint.known)
    assert sha(d.DATA / "pixels.npy") == read(d.NOTE)["files"]["pixels.npy"]
    palette = gen.palette((d.DATA / "pixels.npy").read_bytes())
    claims = art.verify(read(gen.SEAL)["bindings"]["inputs"])
    new = interpretations(src, claims)
    expected = dictionary_labels()
    old = previous_answers()
    for i, (req, row) in enumerate(zip(art.cases(src), raw, strict=True)):
        key = req.key()
        assert row["query"] == key
        drafts = {name: gen.recover(req, palette, row["results"][name]) for name in gen.RUNS}
        if req.kind == "dictionary":
            details = reference_table(src.joint, req, drafts, expected, palette)
        else:
            answers = {name: x.display(src.joint) for name, x in drafts.items()}
            if req.kind == "new":
                v = next(large)
                assert v["query"] == key
                question = gen.prompt_for_previous(src, req, i)
                reply = reader.prior.recover(question, v["results"]["full"])
                answer = reader.prior.inspect(reply, frozen, names)
                if reply is not None:
                    assert answer["hash"] == reply.cells.fingerprint
                answers["full"] = answer
            details = grade_images(req, answers, new, old)
        yield dict(**key, **details)
        if (i + 1) % 512 == 0:
            print("checked", i + 1, flush=True)
    assert next(expected, None) is None and next(large, None) is None and i == 5119


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Require the grade digest")
    r = read(OUT)
    assert r["bindings"] == anchors(r["bindings"]["freeze"]) and sha(TABLE) == r["ledger"]
    return r


def main(pin):
    root = art.cpu()
    t = perf_counter()
    if TABLE.exists() or OUT.exists():
        raise FileExistsError(TABLE)
    bound = anchors(pin)
    result = save_rows(TABLE, scored(bound))
    assert sum(1 for _ in load_rows(TABLE, result)) == 5120
    cost = gen.receipt_for_seal(root, t)
    write(OUT, dict(bindings=bound, ledger=result, requests=5120, conditions=16384, cost=cost))
    print("terminal", result, sha(OUT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
