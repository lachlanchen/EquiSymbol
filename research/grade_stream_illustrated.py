"""Check complete inputs and returned original pixels. Then open the two reserved keys."""

from __future__ import annotations
import base64
import math
import re
import sys
import time
import unicodedata
import numpy as np
import torch

from radial.stream_codec import END, ASSISTANT, READ, LIMIT, V
from radial.stream_edition import portfolio, entry, bind_plain, bind_page
from radial.stream_illustrated_writer import TITLES, ANSWERS, image, camera_pieces
from radial.stream_local_words import realize, Line
from radial.stream_folio import Folio
from radial.stream_weave import Bank
from radial.stream_open_model import pick_indices
from radial.stream_output import output
from radial.stream_dialogue import Turn, input_frame, encode_turn, ID_MASK, ADDRESS, split_request
from radial.stream_exchange import loads
from radial.stream_unified import Model

from research.grade_stream_entry_pairs import same_json, native_trace
from research.grade_stream_history import called, restored, fields, credits, same_raster, INVALID
from research.stream_history_pairs import h, sha, read, write
from research.stream_illustrated_panel import PUBLIC, LOCAL, private, validate
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_illustrated import (
    BASE,
    METHODS,
    ORDER,
    FREEZE,
    DEPLOY,
    settings,
    roster,
    location,
    verify_arm,
    intake,
    capture,
)
from research.emit_stream_inline import cpu, receipt

RESULT = PUBLIC / "result.json"
LEDGER = LOCAL / "scores.jsonl.gz"
SEED = 20261230
SITES = (("glyph-origin", "glyph origin"), ("hanziyuan", "analysis"), ("make-me-a-hanzi", "hint"))
METRICS = (
    "title",
    "entry",
    "ended",
    "valid",
    "name",
    "tone",
    "language",
    "first",
    "second",
    "two",
    "pictures",
    "reversed",
    "invalid_mark",
    "main",
    "cited",
    "grounded",
    "construction",
)


def close(pin):
    if not pin or sha(FREEZE) != pin or not __debug__:
        raise ValueError("Close all outputs before reading references")
    cfg = read(FREEZE)
    plan = cfg["settings"]
    if plan != settings(plan["panel"], plan["choice"], plan["package"]):
        raise ValueError("Study configuration changed")
    requests = roster(plan["panel"])
    for k in METHODS:
        verify_arm(plan, k, cfg["arms"][k], requests)
    if len(requests) != cfg["visits"]:
        raise ValueError("Changed request count")
    return plan, requests


def targets(plan):
    out = {}
    protected = validate(plan["panel"])["samples"]
    for k in ORDER:
        source = private(k, "key")
        if sha(source) != protected[k]["key"]:
            raise ValueError("Wrong original fields")
        out[k] = read(source)
        for ref, item in zip(out[k], protected[k]["cases"], strict=True):
            if (ref["family"], ref["id"], ref["targets"]) != (
                item["family"],
                item["id"],
                item["target_sha"],
            ):
                raise ValueError("Bad reference mapping")
    return out


def text(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def sources(page):
    out = []
    for i, s in enumerate(page.sections, 1):
        for src, field in SITES:
            if (
                s["head"] == page.head
                and src == s["source"]
                and field in s["facts"]
                and field not in s["abridged"]
                and s["facts"][field]
            ):
                out.append((field, i, text(s["facts"][field])))
    return out


def citations(page, s):
    line = text(s or "")
    return [
        (k, j)
        for k, j, p in sources(page)
        if re.search(r"(?<!\w)" + re.escape(f"{p} [{j}]"), line)
        or re.search(re.escape(f"[{j}] {p}") + r"(?!\w)", line)
    ]


def control(agent, q, log):
    # Rebuild both possible consultation prefixes including the public
    # direct-question case where no document turn exists.
    raw = log["raw"]
    call = log["visit"]
    codec = agent.model.codec
    turns = [] if q.question is None else [Turn("image", q.seen.view.text)]
    prefix, mask = input_frame(codec, [*turns, Turn("user", q.query.view.text)])
    doc = None
    key = None
    full = False
    if call is not None:
        ev = call["raw"]
        native_trace(ev, len(prefix))
        assert ev["stop"] == "eos" and not any(v["token"] != v["unconstrained"] for v in ev["steps"])
        key, field = split_request(codec, ev["tokens"])
        doc = called(agent.model.shelf, call, key, field)
        source = doc.text() if doc else "∅"
        ext = [*ev["tokens"], *encode_turn(codec, Turn("source", source), flags=True), ASSISTANT]
        if len(prefix) + len(ext) <= agent.model.language.cfg.context:
            prefix.extend(r & ID_MASK for r in ext)
            mask.extend(bool(r & ADDRESS) for r in ext)
        else:
            full = True
    assert (prefix, mask) == (raw["prompt"], raw["copy"])
    ev = raw["raw"]
    native_trace(ev, len(prefix))
    assert not any(v["token"] != v["unconstrained"] for v in ev["steps"])
    seq = ev["tokens"]
    available = agent.model.language.cfg.context - len(prefix) + 1
    assert len(seq) <= min(ANSWERS, available)
    if full:
        assert not seq
        stop = "context"
    elif call is None and seq[0] == READ:
        try:
            split_request(codec, seq)
        except ValueError:
            stop = "invalid_request"
        else:
            raise ValueError("Suppressed native consultation")
    else:
        assert all(k < LIMIT for k in seq[:-1])
        if seq[-1] == END:
            stop = "eos"
        elif seq[-1] >= LIMIT:
            stop = "control"
        else:
            assert len(seq) == min(available, ANSWERS)
            stop = "cap" if available >= ANSWERS else "context"
    bank = Bank.empty().include(q.seen.folio, pick_indices(q.seen)).page(doc, agent.model.shelf)
    s = output(agent.channel, seq, stop, bank=bank)
    if not same_json(s.receipt(), raw["output"]) or ev["stop"] != stop:
        raise ValueError("Control surface changed")
    visible = restored(agent, log, s)
    return key, doc, s, visible


def reopen(joint, code, original):
    tape = loads(base64.b64decode(code, validate=True), joint)
    result = joint.read(tape)
    assert all(a == b == 0 for a, b in result.errors)
    assert len(original) == len(result.cells)
    for x, y in zip(original.cells, result.cells.cells, strict=True):
        if not same_raster(x, y):
            raise ValueError("Pixel substitution")
    return result.cells


def replay(joint, bound, bank, log, code, budget):
    actions = log["reply"]["actions"]
    if not 1 <= len(actions) <= budget or (actions[-1] != END and len(actions) != budget):
        raise ValueError("Missing end or early intervention")
    if (tuple(log["input_actions"]), tuple(log["positions"])) != (bound.prompt, bound.positions):
        raise ValueError("Source prompt changed")
    assert log["ink"] == bank.fingerprint
    for j, (x, step) in enumerate(zip(actions, log["steps"], strict=True)):
        assert x == step["action"] and j == step["index"] and math.isfinite(step["logp"])
        assert 0 <= step["probability_image"] <= 1
        if bank:
            assert (
                len(step["conditional"]) == len(bound.positions)
                and abs(sum(step["conditional"]) - 1) < 1.0e-5
            )
        else:
            assert not step["field"] and not step["conditional"] and step["probability_image"] == 0
    r = realize(joint, bank, actions)
    if r.raw != log["raw"] or not same_json(r.receipt(), log["reply"]):
        raise ValueError("Reply text disagrees with physical reconstruction")
    reopen(joint, code, r.visual)
    return r


def illustrated(agent, arm, q, log, moved):
    row = log["trace"]
    assert row["method"] == arm and not row["edited"]
    joint = agent.joint
    codec = agent.model.codec
    question, subject = camera_pieces(q)
    ask = bind_plain(codec.encode, question, subject, title=True)
    title = replay(joint, ask, Folio(()), row["call"], log["title"], TITLES)
    literal = title.raw if title.stop == "eos" and title.valid_utf8 else None
    page = agent.model.shelf.lookup(literal) if literal is not None else None
    assert row["head"] == literal and row["found"] == (page is not None)
    assert row["key"] == (page.head if page else None)
    assert row["sections"] == (page.citations() if page else [])
    art = portfolio(page) if page else ()
    if moved:
        art = art[1:] + art[:1]
    bank = []
    ids = []
    for z, w in zip(art, row["illustrations"], strict=True):
        g = image(agent.model.shelf, z)
        assert (z["stage"], z["sha"], z["source"], g.digest) == (
            w["stage"],
            w["sha"],
            w["source"],
            w["image"],
        )
        ids.append(next((i for i, v in enumerate(bank) if same_raster(v, g)), len(bank)))
        if ids[-1] == len(bank):
            bank.append(g)
    material = Line(tuple(ids[x] if isinstance(x, int) else x for x in entry(page, art).pieces))
    page_image = material.render(joint.alphabet.spelling, lambda i: bank[i])
    reopen(joint, log["page"], page_image)
    assert page_image.fingerprint == row["answer"]["source"]
    b = bind_page(codec.encode, question, material)
    r = replay(joint, b, Folio(tuple(bank)), row["answer"], log["visual"], ANSWERS)
    return literal, page, r


def supplemental(score, key, doc, expected, sentence):
    cite = citations(expected, sentence)
    found = doc is not None and doc.head == expected.head
    return dict(
        score,
        title=key == expected.head,
        entry=found,
        cited=bool(cite) and found,
        grounded=bool(score["main"] and cite and found),
        construction=bool(score["main"] and found and any(k != "hint" for k, _ in cite)),
    )


def painted(r, lexicon):
    # A literal U+FFFC, an unfinished UTF-8 byte, or a text glyph with
    # exactly the same ink as an old drawing is not a picture action.
    offset = 0
    buffer = bytearray()
    addresses = []
    pictures = []
    for action in (*r.actions, END):
        if action < END:
            buffer.extend(lexicon[action])
            continue
        offset += len(buffer.decode("utf-8", "surrogateescape"))
        buffer.clear()
        if action == END:
            break
        assert action >= V
        addresses.append(action - V)
        pictures.append(r.visual.cells[offset])
        offset += 1
    if tuple(addresses) != r.addresses or offset != len(r.visual):
        raise ValueError("Unmatched actions and output cells")
    return pictures


def earned(visit, doc, r, page, tone, wanted, lexicon):
    words = r.raw or ""
    pictures = painted(r, lexicon)
    hits = [len(pictures) > i and same_raster(p, pictures[i]) for i, p in enumerate(wanted)]
    assert len(wanted) == 2
    reverse = len(pictures) == 2 and all(same_raster(a, b) for a, b in zip(pictures, reversed(wanted)))
    invalid = bool(INVALID.search(words))
    correct = len(pictures) == 2 and all(hits) and not invalid
    name = page.head in words
    phonetic = bool(set(fields(words)) & set(fields(tone)))
    ok = bool(name and phonetic and r.stop == "eos" and r.valid_utf8)
    outcome = dict(
        name=name,
        tone=phonetic,
        ended=r.stop == "eos",
        valid=r.valid_utf8,
        two=len(pictures) == 2,
        first=hits[0],
        second=hits[1],
        reversed=reverse,
        pictures=correct,
        invalid_mark=invalid,
        language=ok,
        main=correct and ok,
    )
    return supplemental(outcome, visit, doc, page, words)


def grade(agent, tag, inp, i, reference):
    page = agent.model.shelf.lookup(reference["raw"]["c"])
    assert (
        h(page.text()) == reference["page"]
        and reference["id"] == tag["id"]
        and reference["family"] == page.group
    )
    wanted = [image(agent.model.shelf, x) for x in reference["items"]]
    if [g.digest for g in wanted] != reference["targets"] or any(
        x not in page.pictures for x in reference["items"]
    ):
        raise ValueError("Changed reference")
    tone = reference["mandarin"]
    assert tone in [s["facts"].get("Mandarin") for s in page.sections if s["source"] == "unihan"]
    q = intake(agent, tag, inp)
    scores = {}
    times = {}
    rotations = {}
    for k in METHODS:
        p, check = location(k, i)
        (item,) = load_rows(p, read(check)["outputs"])
        if tag != item["tag"] or not same_json(item["source"], capture(q)):
            raise ValueError("Camera output or question changed")
        times[k] = item["seconds"]
        original = item["original"]
        if k == BASE:
            key, doc, r, visible = control(agent, q, original)
            scores[k] = supplemental(
                credits(visible, r, page.head, tone, wanted), key, doc, page, r.text
            )
            continue
        key, doc, r = illustrated(agent, k, q, original, False)
        scores[k] = earned(key, doc, r, page, tone, wanted, agent.joint.alphabet.words)
        shift = item["shifted"]
        rotations[k] = len(portfolio(doc)) > 1 if doc else False
        if rotations[k] != (shift is not None):
            raise ValueError("Unpaired layout change")
        if shift is not None:
            assert shift["trace"]["call"] == original["trace"]["call"]
            assert shift["title"] == original["title"]
            key, p, r = illustrated(agent, k, q, shift, True)
            assert p == doc
            scores[k + "_moved"] = earned(key, doc, r, page, tone, wanted, agent.joint.alphabet.words)
        else:
            scores[k + "_moved"] = scores[k]
    return dict(
        **tag,
        group=page.group,
        camera=q.seen.view.text == page.head if q.question else None,
        available=bool(sources(page)),
        has_construction=any(k != "hint" for k, _ in sources(page)),
        language=("en", "zh")[tag["ordinal"] % 2],
        scores=scores,
        times=times,
        moved=rotations,
    )


def summarize(rows):
    n = len(rows)
    if n != 64 or len({r["group"] for r in rows}) != n:
        raise ValueError("Expected 64 independent families")
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, n, (10000, n))
    outcomes = {}
    all_keys = list(rows[0]["scores"])

    def sums(k, subset):
        return dict(n=len(subset), **{m: sum(int(r["scores"][k][m]) for r in subset) for m in METRICS})

    for k in all_keys:
        outcomes[k] = dict(
            full=sums(k, rows),
            en=sums(k, [r for r in rows if r["language"] == "en"]),
            zh=sums(k, [r for r in rows if r["language"] == "zh"]),
            right=sums(k, [r for r in rows if r["scores"][k]["entry"]]),
            eligible=sums(k, [r for r in rows if r["available"]]),
        )

    def estimate(k, base, m):
        a = np.array([int(r["scores"][k][m]) - int(r["scores"][base][m]) for r in rows])
        ci = np.percentile(a[draw].mean(-1), [2.5, 97.5])
        return dict(
            n=n,
            gains=int(sum(a > 0)),
            losses=int(sum(a < 0)),
            delta=float(a.mean()),
            interval=ci.tolist(),
        )

    cmp = {}
    for k, other in (
        [(b, BASE) for b in METHODS[1:]]
        + [(b, b + "_moved") for b in METHODS[1:]]
        + [("pointer", "ordinary")]
    ):
        cmp[k + "-" + other] = {
            m: estimate(k, other, m) for m in ["title", "pictures", "main", "grounded", "construction"]
        }
    return dict(
        n=n,
        camera=sum(r["camera"] for r in rows) if rows[0]["camera"] is not None else None,
        available=sum(r["available"] for r in rows),
        long=sum(r["has_construction"] for r in rows),
        changed={k: sum(r["moved"][k] for r in rows) for k in METHODS[1:]},
        outcomes=outcomes,
        comparisons=cmp,
        seconds={
            k: {key: math.fsum(r["times"][k][key] for r in rows) for key in rows[0]["times"][k]}
            for k in METHODS
        },
    )


def decision(chosen, output):
    def lower(k, v, a, m):
        return output[k][v]["comparisons"][a][m]["interval"][0]

    def passes(a):
        main = all(2 * output[k][v]["outcomes"][a]["full"]["main"] > 64 for k in ORDER for v in ORDER[k])
        cited = all(
            2 * output[k][v]["outcomes"][a]["eligible"]["grounded"] > output[k][v]["available"]
            for k in ORDER
            for v in ORDER[k]
            if v != "drawing"
        )
        gain = all(lower(k, v, a + "-" + BASE, "main") > 0 for k in ORDER for v in ("typed", "drawing"))
        return dict(
            primary=main, grounding=cited, illustration_gain=gain, qualified=main and cited and gain
        )

    comparison = all(
        lower(k, "typed", "pointer-ordinary", "grounded") > 0
        and lower(k, "drawing", "pointer-ordinary", "main") > -0.05
        for k in ORDER
    )
    results = {a: passes(a) for a in METHODS[1:]}
    return dict(
        chosen=chosen, checks=results, deployment=results[chosen]["qualified"], copy_advantage=comparison
    )


@torch.inference_mode()
def main(pin):
    cg = cpu()
    t = time.perf_counter()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    plan, requests = close(pin)
    refs = targets(plan)
    agent, _ = Model.load(DEPLOY, device="cpu", expected=plan["parent"]["card"])
    rows = []
    try:
        for i, (a, inp) in enumerate(requests):
            rows.append(grade(agent, a, inp, i, refs[a["kind"]][a["ordinal"]]))
            if (i + 1) % 40 == 0:
                print("readback", i + 1, round(time.perf_counter() - t, 2), flush=True)
    finally:
        agent.close()
    summary = {
        k: {v: summarize([r for r in rows if r["kind"] == k and r["view"] == v]) for v in ORDER[k]}
        for k in ORDER
    }
    result = decision(plan["mode"], summary)
    write(
        RESULT,
        dict(
            freeze=pin,
            checks=result,
            by_task=summary,
            ledger=save_rows(LEDGER, rows),
            script=sha(__file__),
            resources=receipt(cg, t),
        ),
    )
    print("assessed", sha(RESULT), result)


if __name__ == "__main__":
    main(sys.argv[1])
