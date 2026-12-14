"""Test passage reading and identity of unseen images after the joint freeze.

No image credit is based on OCR, an embedding or a text key. Both answer
cardinality and the complete output fingerprint have to agree. Selectors
return a bounded interval and have no learned stop.
"""

from __future__ import annotations

import math
from collections import defaultdict
from time import perf_counter
import sys

from research import read_stream_written_answers as reader
from research import score_stream_written_answers as exams
from research import stream_written_cases as plan
from research import emit_stream_written_controls as controls
from research import audit_stream_written_sources as sweep
from research.stream_exam_kit import save_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

study = plan.transfer
RESULT = study.PUBLIC / "results.json"
LEDGER = study.PUBLIC / "grades.jsonl.gz"
CODE = (
    "research/score_stream_written_transfer.py",
    "research/score_stream_written_answers.py",
    "research/grade_stream_replies.py",
    "research/read_stream_written_answers.py",
)
SEED = 8122953
DRAW = 10000
PAGES = ("writer", "pages", "visual")
TEXT = (*PAGES, "cue", "source")


def score_image(out, wanted, foil, *, selector=False):
    """Hash both the single stamp and the whole answer, after lossless readback."""
    if wanted == foil:
        raise ValueError("Ambiguous pictures")
    images = out["images"]
    ends = out["stop"] == ("span" if selector else "eos")
    single = out["cells"] == 1
    available = out["stop"] != "capacity"

    def only(x):
        plain = single and images == [x.digest]
        if plain != (out["hash"] == plan.Folio((x,)).fingerprint):
            raise ValueError("Picture/folio inconsistency")
        return int(ends and out["valid"] and plain)

    hit = only(wanted)
    miss = only(foil)
    a, b = wanted.digest in images, foil.digest in images
    return dict(
        exact=hit,
        foil=miss,
        correct_without_end=int(single and a),
        has_wanted=int(a),
        has_foil=int(b),
        both_pictures=int(a and b),
        neither=int(not a and not b),
        extra=int(out["cells"] > 1),
        empty=int(not out["cells"]),
        supported=int(available),
        complete=int(ends),
        no_end=int(available and not ends),
        controls=int(bool(out["controls"])),
    )


def score_text(out, answers, paragraph, lang, *, selector=False):
    end = out["stop"] == ("span" if selector else "eos")
    text = out["raw"].strip()
    yes, f1 = exams.old.read_score(text, answers, lang)
    ok = end and out["valid"]
    return dict(
        exact=int(ok) * yes,
        extract=int(ok and bool(text) and text in paragraph),
        f1=f1 * int(ok),
        literal=int(ok and text in [s.strip() for s in answers]),
        supported=int(out["stop"] != "capacity"),
        controls=int(bool(out["controls"])),
        complete=int(end),
        cap=int(out["stop"] in ("width", "limit", "cap")),
    )


def selected(doc, item, n, known):
    if n != item["n"] or (item["output"] is None) != (n > controls.CELLS):
        raise ValueError("Unexpected capacity decision")
    if item["output"] is None:
        return reader.inspect(None, None, None)
    page = controls.readback(doc, item["output"])
    spellings = [known(g) for g in page.cells]
    return dict(
        raw="".join("\ufffc" if c is None else c for c in spellings),
        images=[g.digest for c, g in zip(spellings, page.cells, strict=True) if c is None],
        hash=page.fingerprint,
        stop="span",
        valid=True,
        cells=len(page),
        controls=[],
    )


def native(raw, sources, manifest, codec):
    out = {}
    for prompt, y in zip(controls.prompts(sources, manifest, codec), raw, strict=True):
        r = y["reply"]
        uid = y["uid"]
        assert uid == prompt["uid"] and uid not in out and y["length"] == len(prompt["tokens"])
        assert (r is None) == (y["length"] + 48 > 1024)
        if r is None:
            out[uid] = reader.inspect(None, None, None)
            continue
        exams.old.replay("ordinary", codec, prompt["tokens"], r, 48)
        out[uid] = dict(
            raw=r["text"] if r["valid_utf8"] else "",
            valid=r["valid_utf8"],
            stop=r["stop"],
            controls=[-1] if r["stop"] == "control" else [],
        )
    return out


def reconstructed(interpreted, registry):
    raw = controls.authenticated(interpreted["bindings"]["controls"])
    src, manifest = study.requests(sweep.TRANSFER)
    codec, joint = controls.baseline.lexicon()
    text = native(raw["assistant"], src, manifest, codec)
    events = {k: iter(raw[k]) for k in PAGES[1:]}
    events["writer"] = reader.responses("transfer", interpreted, registry)
    for request, address in zip(src, manifest["cases"], strict=True):
        assert request["digests"] == address["pictures"]
        rank = request["rank"]
        qs, docs = study.images(joint, request)
        assert plan.same_ink(qs, docs, address)
        wanted = study.marks(joint, request["article"], request["digests"])
        assert (
            len(wanted) == 2 and wanted[0] != wanted[1] and all(joint.known(g) is None for g in wanted)
        )
        outputs = {}
        for (side, mode, erase), q, doc in study.trials(joint, request):
            uid = f"{rank}/{side}/{mode}/{erase}"
            output = next(events["writer"])
            assert uid == output["uid"] and output["answer"]["stop"] != "capacity"
            answers = dict(writer=output["answer"])
            for k in PAGES[1:]:
                observation = next(events[k])
                assert observation["uid"] == uid
                answers[k] = selected(doc, observation, len(q) + len(doc), joint.known)
            if (mode, erase) == ("original", 0):
                for k in TEXT[3:]:
                    answers[k] = text.pop(f"{rank}/{side}/{k}")
            outputs[(side, mode, erase)] = answers
        assert len(outputs) == 12
        yield request, address, wanted, outputs
    assert all(next(e, None) is None for e in events.values()) and not text


def evaluate(blocks, keys):
    for (req, address, pictures, answers), key in zip(blocks, keys, strict=True):
        chunks, order = study.spans(req, key)
        assert (chunks, order) == (req["chunks"], key["slot"]) and address["rank"] == key["rank"]
        lang = address["language"]
        for (side, mode, erase), arms in answers.items():
            grades = {}
            slot = key["slot"][side] ^ int(mode == "exchange")
            for k, answer in arms.items():
                selector = k in PAGES[1:]
                if mode == "original":
                    grades[k] = score_text(
                        answer, key["answers"][side], req["context"], lang, selector=selector
                    )
                else:
                    grades[k] = score_image(
                        answer, pictures[slot], pictures[1 - slot], selector=selector
                    )
            yield dict(
                rank=key["rank"],
                language=lang,
                track=address["track"],
                side=side,
                mode=mode,
                blank=erase,
                grades=grades,
                same_lengths=len(req["questions"][0]) == len(req["questions"][1]),
            )


def distribution(rows):
    data = defaultdict(dict)
    for r in rows:
        k = (r["mode"], r["blank"], r["side"])
        a = data[r["rank"]]
        if k in a:
            raise ValueError("Duplicate condition")
        a[k] = r["grades"]
    if not data or any(len(a) != 12 for a in data.values()):
        raise ValueError("Incomplete intervention")
    return data


def summarize(data, modes, arms, erase):
    if not data:
        return None
    views = {}
    for who in arms:
        current = {}
        for mode in modes:
            values = [family[(mode, erase, i)][who] for family in data.values() for i in range(2)]
            current[mode] = {
                name: (
                    sum(v[name] for v in values)
                    if name != "f1"
                    else math.fsum(v[name] for v in values) / len(values)
                )
                for name in values[0]
            }
            current[mode]["both"] = sum(
                values[i]["exact"] * values[i + 1]["exact"] for i in range(0, len(values), 2)
            )
        flags = [
            int(all(a[(m, erase, i)][who]["exact"] for m in modes for i in range(2)))
            for a in data.values()
        ]
        views[who] = dict(by_mode=current, all_correct=sum(flags))
    return dict(families=len(data), scores=views)


def paired_difference(data, modes, who, erase, other, blank):
    slots = [(m, i) for m in modes for i in range(2)]

    def array(k, b):
        return [[r[(m, b, i)][k] for m, i in slots] for r in data.values()]

    left, right = array(who, erase), array(other, blank)

    def diff(x, y):
        return exams.interval(list(data), x, y, draws=DRAW, seed=SEED)

    def all_correct(rows):
        return [int(all(q["exact"] for q in items)) for items in rows]

    def grouped(rows, stat):
        return [math.fsum(q[stat] for q in f) / len(f) for f in rows]

    contrasts = dict(all_correct=diff(all_correct(left), all_correct(right)))
    for name in ("exact", "f1"):
        if name in left[0][0]:
            contrasts[name] = diff(grouped(left, name), grouped(right, name))
    return contrasts


def assessment(data, modes):
    if not data:
        return None
    arms = TEXT if modes == ("original",) else PAGES
    report = summarize(data, modes, arms, 0)
    report["blank"] = summarize(data, modes, PAGES, 1)["scores"]
    report["intact_minus_blank"] = {k: paired_difference(data, modes, k, 0, k, 1) for k in PAGES}
    report["writer_minus_control"] = {
        k: paired_difference(data, modes, "writer", 0, k, 0) for k in arms[1:]
    }
    return report


def report(rows):
    grouped = distribution(rows)
    studies = {"text": ("original",), "pictures": ("pictures", "exchange")}
    results = {}
    for key, modes in studies.items():
        arms = TEXT if key == "text" else PAGES

        def fits(a):
            return all(a[(m, 0, i)][k]["supported"] for m in modes for i in range(2) for k in arms)

        valid = {r: a for r, a in grouped.items() if fits(a)}
        results[key] = dict(full=assessment(grouped, modes), common=assessment(valid, modes))
    equal = {r["rank"] for r in rows if r["same_lengths"]}
    results["same_width_blank"] = summarize(
        {r: a for r, a in grouped.items() if r in equal}, studies["pictures"], PAGES, 1
    )
    return results


def decision(results):
    tests = {}
    for lang in ("zh", "en"):
        subset = results.get("original", {}).get(lang)
        if subset is None:
            tests[lang] = dict(families=0, passed=False)
            continue
        d = subset["pictures"]["full"]
        n = d["families"]
        score = d["scores"]["writer"]["all_correct"]
        lo = d["intact_minus_blank"]["writer"]["all_correct"]["interval"][0]
        tests[lang] = dict(
            families=n, all_four=score, lower=lo, passed=n >= 32 and score > n / 2 and lo > 0
        )
    return dict(by_language=tests, passed=all(x["passed"] for x in tests.values()))


def main(pin):
    start = perf_counter()
    root = cpu()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    interpreted, registry = reader.authenticated(pin)
    blocks = list(reconstructed(interpreted, registry))
    if sha(study.KEY) != read(study.STUDY)["key"]:
        raise ValueError("Transferred reference set changed")
    ledger = list(evaluate(blocks, read(study.KEY)))
    assert len(ledger) == 12 * len(blocks) == len(registry["transfer"])
    groups = defaultdict(list)
    for row in ledger:
        groups[(row["track"], row["language"])].append(row)
    output = defaultdict(dict)
    for (track, lang), rows in groups.items():
        output[track][lang] = report(rows)
    result = dict(
        interpreter=pin,
        controls=interpreted["bindings"]["controls"],
        reservation=sweep.TRANSFER,
        code={k: sha(k) for k in CODE},
        seed=SEED,
        draws=DRAW,
        studies=output,
        primary=decision(output),
        ledger=save_rows(LEDGER, ledger),
        cost=receipt(root, start),
    )
    assert result["cost"]["seconds"] < 5400 and result["cost"]["swap_bytes"] == 0
    write(RESULT, result)
    print("Transfer", sha(RESULT), result["primary"], result["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
