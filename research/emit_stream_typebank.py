"""Hold page segmentation, token order and unmodified image payloads fixed."""

from __future__ import annotations

import sys
from pathlib import Path
import time
from research.calibrate_stream_columns import (
    verify_selection,
    checked,
    ROSTER,
    TUNING,
    load_rows,
    save_rows,
    dev,
    inputs,
    display,
    cpu,
    receipt,
    sha,
    write,
    key,
    image_from,
    metric,
)
from research.emit_stream_columns import sealed, digest
from research.stream_print_bank import check, LABELS, PRIVATE, PUBLIC
from research.train_stream_typebank import restore, PINS
from radial.stream_typebank import VIEWS, Matcher
from radial.stream_folio import Folio, Glyph


SETUP = PUBLIC / "development.json"
TUNE = PRIVATE / "development.jsonl.gz"
OUTPUT = PRIVATE / "test.jsonl.gz"
FREEZE = PUBLIC / "freeze.json"


def bindings():
    return {
        str(k): sha(k)
        for k in (
            Path(__file__),
            Path("research/emit_stream_columns.py"),
            Path("radial/stream_typebank.py"),
            Path("radial/stream_folio.py"),
            Path("research/train_stream_typebank.py"),
            Path("radial/stream_factor_code.py"),
            Path("research/grade_stream_typebank.py"),
        )
    }


def exposed(bank, names, folio, mode, vec):
    answer = bank.predict(vec)
    indexes = bank.recover(answer)
    if len(folio) != len(indexes):
        raise ValueError("count drift")
    message = "".join(names[j] for j in indexes)
    return dict(
        mode=mode,
        wire=answer.packet.hex(),
        visual=answer.bank,
        words=message,
        sha=key(message),
        scores=answer.scores,
        margins=answer.leads,
    )


def replay(bank, names, value):
    payload = bytes.fromhex(value["wire"])
    digits = bank.channel.recover(payload)
    if (
        any(a or b for a, b in digits.errors)
        or value["visual"] != bank.sha
        or value["words"] != "".join(names[i] for i in digits.ids)
        or key(value["words"]) != value["sha"]
    ):
        raise ValueError("address reconstruction failed")
    return digits.ids


def place(page, items, phase):
    cells = []
    for item in items:
        rect = tuple(item["rect" if phase == "dev" else "box"])
        x, y, r, b = rect
        if not (0 <= x < r <= page.width and 0 <= y < b <= page.height):
            raise ValueError("out of page")
        c = Glyph.from_image(
            page.crop(rect), box=rect, line=item["column" if phase == "dev" else "line"]
        )
        if phase == "test" and digest(c.rgba) != item["rgba"]:
            raise ValueError("page cell changed")
        cells.append(c)
    return Folio(tuple(cells))


def open_model(pin):
    check(PINS, LABELS)
    net, table = restore(pin)
    labels = LABELS.read_text(encoding="utf8")
    if len(labels) != table.channel.legal:
        raise ValueError("incomplete transcription")
    return Matcher(net), table, labels


def infer(model, case, pixels, fixed, phase, modes):
    engine, table, names = model
    tic = time.perf_counter()
    if case["ordinal"] != fixed["ordinal"] or case["image"] != fixed["image"]:
        raise ValueError("unpaired impression")
    record = dict(
        ordinal=case["ordinal"], image=case["image"], group=case["group"], deferred=fixed["deferred"]
    )
    if fixed["deferred"]:
        previous = fixed["columns"]["text"] if phase == "test" else fixed["message"]
        record.update(
            answers={m: dict(mode=m, words=previous, sha=key(previous)) for m in modes}, cells=0
        )
    else:
        plane = image_from(pixels)
        source = place(plane, fixed["boxes" if phase == "dev" else "attributes"], phase)
        if not len(source) or (phase == "test" and source.fingerprint != fixed["images"]):
            raise ValueError("different original stream")
        vectors = engine.views(source)
        answers = {m: exposed(table, names, source, m, vectors[m]) for m in modes}
        for a in answers.values():
            assert len(replay(table, names, a)) == len(source)
        record.update(answers=answers, cells=len(source), fingerprint=source.fingerprint)
    return dict(**record, seconds=time.perf_counter() - tic)


def develop(fit, geometry):
    cg = cpu()
    tic = time.perf_counter()
    if SETUP.exists() or TUNE.exists():
        raise FileExistsError("calibration fixed")
    selection = verify_selection(geometry)
    code = bindings()
    model = open_model(fit)
    rows = [r for r in load_rows(TUNING, selection["private"]) if r["arm"] == selection["best"]]
    assert len(rows) == 24
    metrics = {a: [] for a in (*VIEWS, "ctc")}
    trials = []
    for (case, raw), r, (c, _, _, text) in zip(inputs(ROSTER, "dev"), rows, dev(ROSTER), strict=True):
        assert c == case and r["score"] == metric(text, r["message"])
        entry = infer(model, case, raw, r, "dev", VIEWS)
        trials.append(entry)
        metrics["ctc"].append(r["score"])
        for a in VIEWS:
            metrics[a].append(metric(text, entry["answers"][a]["words"]))
    summary = {a: display(v) for a, v in metrics.items()}
    assert summary["ctc"]["scores"] == selection["alternatives"][selection["best"]]["scores"]
    winner = min(VIEWS, key=lambda a: summary[a]["mean_book_cer"])
    assert code == bindings()
    write(
        SETUP,
        dict(
            fit=fit,
            sources=PINS,
            geometry=geometry,
            policy=selection["best"],
            selection=winner,
            pages=len(rows),
            rows=save_rows(TUNE, trials),
            roster=ROSTER,
            bindings=code,
            summary=summary,
            cost=receipt(cg, tic),
        ),
    )
    print(sha(SETUP), winner, {a: b["mean_book_cer"] for a, b in summary.items()})


def audit(pin):
    proof = checked(FREEZE, pin)
    plan = checked(SETUP, proof["development"])
    if (
        not plan["bindings"] == proof["bindings"] == bindings()
        or not plan["fit"] == proof["fit"]
        or plan["sources"] != PINS
        or proof["roster"] != ROSTER
        or plan["selection"] != proof["mode"]
        or sha(TUNE) != plan["rows"]
    ):
        raise ValueError("changed evaluation")
    freeze, prior = sealed(proof["columns"])
    if plan["geometry"] != freeze["selection"]:
        raise ValueError("geometry mismatch")
    _, bank, names = open_model(proof["fit"])
    observed = list(load_rows(OUTPUT, proof["rows"]))
    if len(observed) != proof["pages"]:
        raise ValueError("missing pages")
    for old, row in zip(prior, observed, strict=True):
        for field in ("ordinal", "image", "group", "deferred"):
            if old[field] != row[field]:
                raise ValueError("misassigned page")
        (mode,) = row["answers"]
        answer = row["answers"][mode]
        if mode != proof["mode"] or key(answer["words"]) != answer["sha"]:
            raise ValueError("post hoc policy")
        if old["deferred"]:
            if old["columns"]["text"] != answer["words"]:
                raise ValueError("wrong fallback")
        elif (
            old["images"] != row["fingerprint"]
            or len(old["attributes"]) != len(replay(bank, names, answer))
            or len(old["attributes"]) != row["cells"]
        ):
            raise ValueError("incomplete or different strips")
    return proof, observed, prior


def emit(pin, other):
    cg = cpu()
    tic = time.perf_counter()
    if FREEZE.exists() or OUTPUT.exists():
        raise FileExistsError("preserve original")
    plan = checked(SETUP, pin)
    code = bindings()
    prior, rows = sealed(other)
    if code != plan["bindings"] or prior["selection"] != plan["geometry"] or plan["roster"] != ROSTER:
        raise ValueError("invalid development selection")
    model = open_model(plan["fit"])
    mode = plan["selection"]
    result = []
    for (case, raw), r in zip(inputs(ROSTER, "test"), rows, strict=True):
        result.append(infer(model, case, raw, r, "test", [mode]))
        if len(result) % 16 == 0:
            print(len(result), round(time.perf_counter() - tic, 2), flush=True)
    assert code == bindings() and sha(SETUP) == pin
    write(
        FREEZE,
        dict(
            development=pin,
            fit=plan["fit"],
            mode=mode,
            columns=other,
            roster=ROSTER,
            pages=len(result),
            rows=save_rows(OUTPUT, result),
            bindings=code,
            cells=sum(r["cells"] for r in result),
            deferred=sum(r["deferred"] for r in result),
            cost=receipt(cg, tic),
        ),
    )
    audit(sha(FREEZE))
    print(sha(FREEZE), receipt(cg, tic))


if __name__ == "__main__":
    {"dev": develop, "emit": emit}[sys.argv[1]](*sys.argv[2:])
