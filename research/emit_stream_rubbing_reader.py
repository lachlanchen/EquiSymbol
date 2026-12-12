"""Test the first photographic branch and the complete model on every proposed rubbing."""

import argparse
from collections import Counter
from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile, ZIP_STORED
import numpy as np
import torch

from radial.stream_unified import Model
from radial.stream_tape import Joint
from radial.stream_folio import Folio
from radial.stream_actions import Alphabet
from radial.stream_exchange import dumps, loads
from radial.stream_old_print import OldPrint
from radial.stream_tablet_camera import Tablet
from radial.stream_rubbing_reader import Rubbing, QUALITY, PREDICTION
from radial.stream_vision import image_from
from research.package_stream_chat import checked as package, DEPLOY
from research import emit_stream_series_gate as old
from research.emit_stream_material import pictures, PIN
from research.emit_stream_plates import records, SOURCE
from research.emit_stream_whole_drawing import carry
from research.check_stream_old_print import inputs, ROSTER
from research.emit_stream_consensus_drawing import select_field, threshold, admitted, patch, TRACER
from research.stream_rubbings import source, cpu, receipt, verify, write, sha, PUBLIC, ROOT
from research.stream_exam_kit import save_rows, load_rows

PLAN = "507ce9721ffe1f87749c58a7d01105b992c2de6021e706d80692f9c29bf1b34b"
VERTICAL = "746118d973a8a3cabb2ab8392ce896ae650dbad5b1b39834ec2885e1c33e2366"
OUT = PUBLIC / "replay"
TEMP = ROOT / "replay"
FREEZE = OUT / "freeze.json"
EVENTS = TEMP / "responses.jsonl.gz"
SHEETS = TEMP / "pixels.zip"
MASKS = TEMP / "masks.npz"


def code():
    return {
        p: sha(p)
        for p in (
            "research/emit_stream_rubbing_reader.py",
            "radial/stream_rubbing_reader.py",
            "radial/stream_unified.py",
            "radial/stream_tape.py",
            "radial/stream_folio.py",
            "radial/stream_rubbing_camera.py",
            "radial/stream_plate_scale.py",
            "radial/stream_plate_consensus.py",
            "radial/stream_tracing.py",
            "radial/stream_material.py",
            "radial/stream_old_print.py",
            "radial/stream_tablet_camera.py",
            "research/emit_stream_series_gate.py",
        )
    }


def cases(reference, details):
    """Reconstruct the historical gate inputs and then supply the three extra collections."""
    seen = {r["signature"] for r in details}
    stream = iter(reference)

    def common(panel, group, key, picture):
        item = next(stream)
        if (panel, group, key, old.signature(picture)) != (
            item["panel"],
            item["role"],
            item["key"],
            item["signature"],
        ):
            raise ValueError("Picture order or content changed")
        seen.add(item["signature"])
        return panel, group, key, picture, item

    for panel, group, key, picture in old.subjects(source(old.RUBBING)):
        yield common(panel, group, key, picture)
    used = {v for _, r in old.groups("test") for v in r["inputs"]}
    for group, seq, picture in old.strips("test", 401997, used, {}):
        key = old.signature(picture)
        if key not in seen:
            assert not used.intersection(seq)
            yield common("additional", group, key, picture)
    assert next(stream, None) is None
    for key, picture in pictures("test", PIN):
        yield "clay", "tablet", key, picture, None
    for item, im in records("test", SOURCE):
        yield "charts", "chart", item["png"], im, None
    for item, raw in inputs(ROSTER, "test"):
        yield "columns", "vertical", item["image"], image_from(raw), None


def wire(folio, joint):
    old_tape = joint.encode(folio)
    raw = dumps(old_tape)
    back = joint.read(loads(raw, joint))
    if back.cells.fingerprint != folio.fingerprint:
        raise ValueError("Foreign or changed visual tape")
    return dict(
        file=sha256(raw).hexdigest(),
        bytes=len(raw),
        actions=len(back.addresses),
        bank=len(old_tape.bank),
    )


def carry_both(a, b, folio):
    state = dict(native=wire(folio, a.joint), partner=wire(folio, b))
    assert a.see(folio).seen.folio.fingerprint == folio.fingerprint
    assert Folio.join(folio.pages()).fingerprint == folio.fingerprint
    assert a.see(a.joint.encode(folio)).seen.folio.fingerprint == folio.fingerprint
    return state


@torch.inference_mode()
def run(pack, metrics):
    t = perf_counter()
    owner = cpu()
    if not __debug__ or sha(OUT / "plan.md") != PLAN or metrics != PREDICTION:
        raise ValueError("Expected the registered setup")
    if any(p.exists() for p in (FREEZE, EVENTS, SHEETS, MASKS)):
        raise FileExistsError("Existing publication")
    TEMP.mkdir(exist_ok=True)
    pins = code()
    approval = verify(old.PUBLIC / "result.json", QUALITY)
    release = verify(old.FREEZE, approval["freeze"])
    gate = verify(old.PUBLIC / "fit.json", release["fit"])
    details = verify(old.DETAIL, gate["train"])
    recorded = load_rows(old.SCORES, release["rows"])
    base = package(pack)
    a, _ = Model.load(DEPLOY, expected=base["package"], with_shelf=False, books=True)
    OldPrint.attach(a, VERTICAL)
    Tablet.attach(a)
    branch = Rubbing.attach(a)
    b = Joint(Alphabet.qwen(a.joint.alphabet.spelling))
    _, method = admitted(TRACER)
    assert a.camera.detector.branches[0] is branch
    ready = perf_counter()
    counts = Counter()
    sizes = Counter()
    masks = []
    trivial = []
    used = 0

    def answer(archive):
        nonlocal used
        for i, (part, kind, key, pic, recorded_item) in enumerate(cases(recorded, details)):
            tick = perf_counter()
            score = branch.gate.score(pic)
            positive = score >= branch.gate.minimum
            if recorded_item is not None:
                assert positive == recorded_item["decision"], (i, score, recorded_item["score"])
            # Call the public branch separately on every refusal. For a positive hit the
            # photograph goes through Model.see, including the general camera ordering.
            if not positive:
                assert branch(pic) is None
                accepted = False
            else:
                checked = branch.inspect(pic)
                accepted = checked is not None
                if not accepted:
                    assert branch(pic) is None
            note = dict(
                index=i,
                part=part,
                kind=kind,
                key=key,
                ordinal=counts[part],
                score=score,
                material=positive,
                accepted=accepted,
                original_score=recorded_item["score"] if recorded_item else None,
                screen_seconds=perf_counter() - tick,
            )
            counts[part] += 1
            if accepted:
                start = perf_counter()
                obs = a.see(pic)
                seen = obs.seen
                seen.verify()
                orig = seen.folio
                if seen.kind != "rubbing" or orig.fingerprint != checked.signs.fingerprint:
                    raise ValueError("Public image bypassed the qualified sensor")
                assert obs.carriers[0]["sha256"] == orig.fingerprint
                assert all(c.text is None and c.suggested is None for c in orig.cells)
                for cell in orig.cells:
                    assert cell.rgba == checked.plane.crop(cell.box).convert("RGBA").tobytes()
                note["seconds"] = perf_counter() - start
                start = perf_counter()
                tracing = branch.draw(seen)
                note["draw_seconds"] = perf_counter() - start
                out = tracing.output
                n = len(orig)
                note["detail"] = checked.detail
                note["rects"] = [dict(box=c.box, score=c.confidence, line=c.line) for c in orig.cells]
                for version, f in (("original", orig), ("prediction", out)):
                    note[version] = dict(
                        fingerprint=f.fingerprint,
                        frames=carry(archive, version, i, f),
                        **carry_both(a, b, f),
                    )
                black = np.stack([c.pixels()[:, :, 0] == 0 for c in out.cells])
                assert np.array_equal(
                    black, tracing.logits >= np.log(tracing.cutoff / (1.0 - tracing.cutoff))
                )
                colors = np.stack([patch(c) for c in orig.cells])
                masks.append(black)
                trivial.append(
                    threshold(select_field(colors, method["plane"]), method["q"], method["flip"])
                )
                note["at"] = used
                sizes[part] += n
                used += n
            if (i + 1) % 64 == 0:
                print(i + 1, part, used, round(perf_counter() - t, 2), flush=True)
            yield note

    with ZipFile(SHEETS, "x", compression=ZIP_STORED) as z:
        digest = save_rows(EVENTS, answer(z))
    with MASKS.open("xb") as h:
        np.savez_compressed(h, brush=np.concatenate(masks), base=np.concatenate(trivial))
    assert pins == code() and sha(EVENTS) == digest
    write(
        FREEZE,
        dict(
            plan=PLAN,
            package=pack,
            previous=metrics,
            gate=QUALITY,
            code=pins,
            vertical=VERTICAL,
            ledger=digest,
            archive=sha(SHEETS),
            masks=sha(MASKS),
            counts=counts,
            signs=sizes,
            loaded=ready - t,
            cost=receipt(owner, t),
        ),
    )
    print(sha(FREEZE), counts, sizes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pack")
    p.add_argument("metrics")
    run(**vars(p.parse_args()))
