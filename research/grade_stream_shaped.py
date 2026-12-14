"""Score returned picture intervals after authenticating every anonymous reply."""

import sys
from time import perf_counter
from zipfile import ZipFile

from radial.stream_shaping import Shaper
from research import (
    emit_stream_shaped as run,
    print_stream_shaped as images,
    reserve_stream_shaped as data,
)
from research import grade_stream_page_quotation as study
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

LEDGER = data.PRIVATE / "scores.jsonl.gz"
RESULT = data.PUBLIC / "result.json"
SCRIPT = "research/grade_stream_shaped.py"


def labels(engine, entry, key):
    page = engine(entry["context"])
    assert page.fingerprint == entry["ink"] and list(page.offsets) == key["offsets"]
    words = key["answers"]
    spans = []
    images = []
    for answer in words:
        starts = []
        fingerprints = set()
        for term, locations in answer.items():
            assert locations == data.occurrences(page, term)
            for left, right in locations:
                ink = page.cells.take(range(left, right))
                assert page.recover(left, ink) == term
                starts.append((left, right))
                fingerprints.add(ink.fingerprint)
        assert starts
        spans.append(starts)
        images.append(fingerprints)
    assert data.prior.prior.unique(*words)
    return page, words, spans, images


def mark(doc, slot, reply):
    page, words, spans, images = doc
    i, j = reply["left"], reply["right"]
    physical = page.cells.take(range(i, j))
    assert physical.fingerprint == reply["sha256"]
    assert reply["anonymous"] == list(range(j - i)) and j > i and reply["stop"] == "edge"
    answer = page.recover(i, physical)
    same_position = (i, j) in spans[slot]
    same_image = reply["sha256"] in images[slot]
    same_text = answer in words[slot]
    assert same_text == same_position
    assert not same_position or same_image
    overlap = study.earlier.overlap(
        dict(valid=True, left=i, answer_length=j - i, literal=same_text), spans[slot]
    )
    return dict(
        exact=same_position and same_image,
        literal=same_text,
        valid=True,
        unencoded=True,
        normalized=data.norm(answer) in {data.norm(x) for x in words[slot]},
        other=answer in words[1 - slot],
        collision=same_image and not same_text,
        ambiguous_visual=same_image and reply["sha256"] in images[1 - slot],
        characters=len(answer),
        cells=j - i,
        sha256=reply["sha256"],
        **overlap,
    )


def table(rows):
    if not rows:
        return dict(articles=0, questions=0)
    census = study.summarize(rows)
    for arm in run.transfer.KEYS:
        m = census["measures"][arm]
        assert m["literal"] == m["exact"] == m["exact_unnamed"]
        m["same_as_both_drawings"] = sum(r["arms"][arm]["ambiguous_visual"] for r in rows)
    return census


def decision(t):
    ok = t["articles"] >= 32
    if not t["articles"]:
        return dict(sufficient=False, pass_transfer=False)
    intervals = t["differences"]
    paired = all(intervals["pages/" + k]["paired"]["lower"] > 0 for k in ("random", "fast"))
    individual = intervals["pages/pages-erased"]["single"]["lower"] > 0
    return dict(
        sufficient=ok, both_paired=paired, erasure=individual, pass_transfer=ok and paired and individual
    )


def main(pin, roster):
    start = perf_counter()
    root = cpu()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("No revision to graded output")
    seal, answers = run.validate(pin, roster)
    inputs = images.inputs(roster)
    _, joint = run.transfer.lexicon()
    with ZipFile(images.PACKET) as archive:
        verified = study.recover_raw(
            run.FOLDER, seal, inputs, answers, joint, lambda _, r: images.resolve(archive, r)
        )
    sources = images.selected(roster)
    # Sole authorized reference join. Answers were previously separate from the image packet.
    if sha(data.SOLUTIONS) != read(data.CANDIDATES)["references"] or sha(run.FREEZE) != pin:
        raise ValueError("The original references or output receipt changed")
    bank = read(data.SOLUTIONS)
    painter = Shaper()
    ledger = []
    for index, entry in enumerate(sources):
        proof = labels(painter, entry, bank[entry["rank"]])
        for slot, q in enumerate(entry["queries"]):
            output = answers[2 * index + slot]
            assert output["q_pixels"] == q["ink"] and output["p_pixels"] == entry["ink"]
            arms = {k: mark(proof, slot, output["arms"][k]) for k in run.transfer.KEYS}
            ledger.append(
                dict(doc=index, slot=slot, lang=entry["language"], rank=entry["rank"], arms=arms)
            )
    tables = {k: table([r for r in ledger if r["lang"] == k]) for k in data.LANGUAGES}
    decisions = {lang: decision(t) for lang, t in tables.items()}
    assert len(ledger) == len(answers) == 2 * sum(t["articles"] for t in tables.values())
    save_rows(LEDGER, ledger)
    info = dict(
        protocol=data.RULE,
        script=sha(SCRIPT),
        check=sha(study.SCRIPT),
        freeze=pin,
        roster=roster,
        ledger=sha(LEDGER),
        raw_check=verified,
        languages=tables,
        overall_descriptive=table(ledger),
        decisions=decisions,
        summary_seed=study.SEED,
        draws=study.DRAWS,
        cost=receipt(root, start),
    )
    assert info["cost"]["seconds"] < 5400 and not info["cost"]["swap_bytes"]
    write(RESULT, info)
    print(sha(RESULT), decisions, info["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
