"""Read the registered test images, without a question, label or dictionary."""

from __future__ import annotations

import sys
import time
from hashlib import sha256

from .calibrate_stream_columns import (
    verify_selection,
    checked,
    ROSTER,
    PUBLIC,
    LOCAL,
    detector,
    Policy,
    load_camera,
    inputs,
    sha,
    write,
    cpu,
    receipt,
    key,
    save_rows,
    load_rows,
)
from .check_stream_ancient_camera import camera
from .stream_ancient_material import roster

from radial.stream_actions import Alphabet
from radial.stream_tape import Joint
from radial.stream_exchange import dumps, loads
from radial.stream_vision import image_from
from radial.stream_folio import Folio

AUDIT = PUBLIC / "enumeration.json"
FREEZE = PUBLIC / "freeze.json"
ROWS = LOCAL / "test-predictions.jsonl.gz"


def digest(data):
    return sha256(data).hexdigest()


def auxiliary():
    return {
        str(k): sha(k)
        for k in [
            PUBLIC / "decoding.md",
            "research/check_stream_columns.py",
            "research/emit_stream_columns.py",
            "radial/stream_actions.py",
            "radial/stream_visual_slots.py",
            "radial/stream_symbols.py",
        ]
    }


def sealed(pin):
    frozen = checked(FREEZE, pin)
    if frozen["bindings"] != auxiliary() or frozen["roster"] != ROSTER:
        raise ValueError("Recheck measurement sources")
    choice = verify_selection(frozen["selection"])
    audit = checked(AUDIT, frozen["audit"])
    if not audit["pass_all"] or audit["selection"] != frozen["selection"]:
        raise ValueError("Missing full-vocabulary comparison")
    cases = roster(ROSTER)["cases"]["test"]
    rows = list(load_rows(ROWS, frozen["rows"]))
    if len(rows) != len(cases) or len(rows) != frozen["pages"] or len(rows) < 64:
        raise ValueError("Incomplete panel")
    for n, (row, target) in enumerate(zip(rows, cases, strict=True)):
        if (
            row["ordinal"] != n
            or target["ordinal"] != n
            or row["image"] != target["image"]
            or row["group"] != target["group"]
            or row["policy"] != choice["best"]
        ):
            raise ValueError("Unidentified page")
        for arm in ("old", "columns"):
            if key(row[arm]["text"]) != row[arm]["sha"]:
                raise ValueError("Missing native reply")
        if set(row["transport"]) != {"compact", "partner"}:
            raise ValueError("Missing physical check")
    return frozen, rows


def carrier(joint, folio):
    """Transmit no proposed labels. Read back from standalone bytes."""
    tic = time.perf_counter()
    tape = joint.encode(folio.strip_labels())
    payload = dumps(tape)
    decoded = joint.read(loads(payload, joint))
    recovered = decoded.cells
    if any(a or b for a, b in decoded.errors) or len(recovered) != len(folio):
        raise RuntimeError("Transmission failure")
    if recovered.fingerprint != folio.fingerprint or any(
        (a.width, a.height, a.rgba) != (b.width, b.height, b.rgba)
        for a, b in zip(folio.cells, recovered.cells, strict=True)
    ):
        raise RuntimeError("A source rectangle changed")
    return dict(
        sha=digest(payload),
        vocabulary=joint.vocab,
        words=len(decoded.addresses),
        side=joint.code.side,
        address_bytes=len(tape.words),
        encoded_bytes=len(payload),
        distinct=len(tape.bank),
        unassigned=len(decoded.objects),
        bank_bytes=sum(len(c.rgba) for c in tape.bank.cells),
        correct=len(recovered),
        seconds=time.perf_counter() - tic,
    )


def observed(seen, error, elapsed):
    word = seen.view.text if seen else ""
    return dict(
        text=word,
        sha=key(word),
        elapsed=elapsed,
        kind=seen.kind if seen else None,
        proposed=len(word),
        image_cells=len(seen.folio) if seen else 0,
        error=error,
    )


def collect(case, raw, agent, layer, joints, name):
    page = image_from(raw)
    tic = time.perf_counter()
    parent, problem = camera(agent, raw)
    orig = observed(parent, problem, time.perf_counter() - tic)
    tic = time.perf_counter()
    fresh = layer(page)
    elapsed = time.perf_counter() - tic
    projected = fresh if fresh is not None else parent
    attempt = observed(
        projected, None if fresh else problem, elapsed + (0.0 if fresh else orig["elapsed"])
    )
    if projected is not None:
        projected.verify()
    folio = projected.folio if projected else Folio(())
    attrs = []
    for c in folio.cells:
        if fresh and (not c.box or c.rgba != page.crop(c.box).convert("RGBA").tobytes()):
            raise RuntimeError("Missing actual original pixels")
        attrs.append(
            dict(box=c.box, line=c.line, guess=c.suggested, score=c.confidence, rgba=digest(c.rgba))
        )
    # Decode the framed version as an unlabelled bitmap, without using the paper's letters.
    pictures = tuple(folio.pages())
    reread = Folio(tuple(g for png in pictures for g in Folio.read(png).cells))
    assert folio.fingerprint == reread.fingerprint
    return dict(
        ordinal=case["ordinal"],
        group=case["group"],
        image=case["image"],
        size=page.size,
        policy=name,
        old=orig,
        columns=attempt,
        deferred=fresh is None,
        attributes=attrs,
        source_plane="original" if fresh else "prior",
        images=folio.fingerprint,
        frame_hashes=list(map(digest, pictures)),
        frame_bytes=sum(map(len, pictures)),
        rgba_bytes=sum(len(c.rgba) for c in folio.cells),
        transport={name: carrier(v, folio) for name, v in joints.items()},
    )


def run(selection, audit):
    start = time.perf_counter()
    cg = cpu()
    if FREEZE.exists() or ROWS.exists():
        raise FileExistsError("Keep frozen panel")
    choice = verify_selection(selection)
    full = checked(AUDIT, audit)
    assert full["selection"] == selection and full["pass_all"]
    assert full["code"] == sha("research/check_stream_columns.py")
    links = auxiliary()
    agent = load_camera()
    records = []
    try:
        rule = Policy(**choice["policies"][choice["best"]])
        layer = detector(agent, choice["fit"], rule)
        joints = {"compact": agent.joint, "partner": Joint(Alphabet.qwen(agent.joint.alphabet.spelling))}
        for x, raw in inputs(ROSTER, "test"):
            records.append(collect(x, raw, agent, layer, joints, choice["best"]))
            if len(records) % 8 == 0:
                print(len(records), round(time.perf_counter() - start, 3), flush=True)
    finally:
        agent.close()
    assert links == auxiliary() and choice == verify_selection(selection)
    result = dict(
        selection=selection,
        audit=audit,
        roster=ROSTER,
        bindings=links,
        pages=len(records),
        rows=save_rows(ROWS, records),
        cost=receipt(cg, start),
    )
    write(FREEZE, result)
    sealed(sha(FREEZE))
    print("sealed", sha(FREEZE), result["rows"], result["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
