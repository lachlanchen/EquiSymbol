"""Transfer to the public research images. The recognition functions receive decoded pixels only."""

from __future__ import annotations
from hashlib import sha256
import os
import time
import sys
import resource
import math
import cv2
import torch
import numpy as np
from torch.nn import functional as F

from radial.stream_brush import Reader, tile, WIDTHS
from radial.stream_unified import Model
from radial.stream_uncoded import KeepInk
from research.check_stream_seven_scripts import inspect, bind
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read, write
from research.prepare_stream_calligraphy import image_rows, PREP, DIR, FOLDER
from research.package_stream_chat import DEPLOY
from research.select_stream_brush import ADDRESS, RELEASE, restore
from research import train_stream_brush as fit


PRIOR = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
INPUT = "0db1c02a24f4825ea0419b2c78cd7d25ba390d5b131fd870f67213a27e20d27e"
AUDIT = "6e7bb224fc835961cc8e318dd30264ff288767b8fdf9620e73f497a1626f869f"
VERIFY = FOLDER / "verification.json"
HOME = FOLDER / "reading"
LEDGER = DIR / "readings.jsonl.gz"
FREEZE = HOME / "freeze.json"
CHUNK = 32


def verify(selection, model):
    if (
        not __debug__
        or sha(PREP) != INPUT
        or sha(VERIFY) != AUDIT
        or sha(DEPLOY) != PRIOR
        or sha(RELEASE) != selection
        or sha(ADDRESS) != model
    ):
        raise ValueError("Unrecognized inputs")
    release = read(RELEASE)
    if (
        release["release"] != model
        or release["export"] != read(ADDRESS)
        or release["code"] != sha("research/select_stream_brush.py")
    ):
        raise ValueError("Export mismatch")
    contract = {**bind(), **fit.lock(fit.DIGEST)}
    names = [
        "research/emit_stream_brush.py",
        "research/select_stream_brush.py",
        "research/prepare_stream_calligraphy.py",
        "radial/stream_factor_code.py",
        "radial/stream_field.py",
    ]
    contract.update({p: sha(p) for p in names})
    return release, dict(
        plan=fit.DIGEST,
        selection=selection,
        model=model,
        preparation=INPUT,
        check=AUDIT,
        prior=PRIOR,
        code=contract,
    )


def groups(pin):
    chunk = []
    for r, im in image_rows(pin):
        # Admit only image bytes. Keep labels, script and path identity out of inference.
        chunk.append((r["sha"], im))
        if len(chunk) == CHUNK:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def calls(net, images, labels, widths):
    z, style = net.features(images)
    decisions = {}
    for width in widths:
        logits = net.logits(z, width)
        rank = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :5]
        decisions[width] = [tuple(labels[j] for j in row) for row in rank.tolist()]
    return decisions, style.argmax(1).tolist()


def intervention(reader, field, top):
    grid = reader.grid
    original = reader.letters.index(top)
    address = (original + 1) % grid.count
    code = grid.code(address)
    # The 32-scaled norm limit makes this a fixed, unambiguous perturbation.
    from radial.stream_field import walsh

    muted = walsh(field + 80 * code)[: grid.count]
    if int(muted.argmax()) != address:
        raise AssertionError("Field change did not control the reading")
    p = grid.carrier
    wire = p.pack([original])
    faults = p.side // 4 - 1
    q = np.unpackbits(np.frombuffer(wire, dtype="u1")).reshape(2, p.side)
    q[:, :faults] ^= 1
    decoded = p.recover(np.packbits(q).tobytes())
    assert decoded.ids == (original,) and decoded.errors == ((faults, faults),)
    q[0, faults] ^= 1
    try:
        p.recover(np.packbits(q).tobytes())
    except ValueError:
        return dict(recovered=faults, rejected=faults + 1, changed=True)
    raise ValueError("Accepted a boundary fault")


def batch(pictures, camera, policy, detector, models, reader, start):
    begin = time.perf_counter()
    earlier = [inspect(camera, policy, detector, image) for image in pictures]
    raw = time.perf_counter()
    marks = [tile(im) for im in pictures]
    if any(m is None for m in marks):
        raise ValueError("Unexpected blank in verified inventory")
    values = torch.from_numpy(np.stack(marks))[:, None].float() / 255.0
    new, style = calls(models["nested"], values, reader.letters, WIDTHS)
    direct, _ = calls(models["direct"], values, reader.letters, (128,))
    old_head = time.perf_counter()
    more = reader.batch(pictures, field=True)
    computed = time.perf_counter()
    h, _ = reader.model.features(values)
    linear = reader.model.logits(h)
    unitarily = 32 * F.linear(
        F.normalize(h.double(), dim=1), F.normalize(reader.model.names.double(), dim=1)
    )
    outputs, fields = reader.grid.scores(h)
    ref = unitarily.argmax(-1)
    scalar = linear.argmax(-1)
    largest = (outputs - unitarily).abs().amax(1).tolist()
    max_float = (linear - outputs).abs().amax(1).tolist()
    out = []
    for i, (image, before, a) in enumerate(zip(pictures, earlier, more, strict=True)):
        digest = sha256(image.convert("RGBA").tobytes()).hexdigest()
        assert a.glyph.rgba == image.convert("RGBA").tobytes()
        assert digest == before["visual"]["rgba"]
        assert a.glyph.text is None and a.ink.project() == "\ufffc"
        assert a.field.equal(fields[i]) and math.isfinite(max_float[i])
        out.append(
            dict(
                prior=before,
                direct=direct[128][i],
                nested={str(w): proposals[i] for w, proposals in new.items()},
                style=style[i],
                reading=a.summary(),
                linear=reader.letters[scalar[i]],
                fp64=reader.letters[ref[i]],
                delta=largest[i],
                float_error=max_float[i],
                check=intervention(reader, a.field, a.guesses[0])
                if start + i in (0, 1, 3240, 3241)
                else None,
            )
        )
    return out, dict(n=len(out), old=raw - begin, comparisons=old_head - raw, coded=computed - old_head)


@torch.inference_mode()
def main(selection, model):
    started = time.perf_counter()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if LEDGER.exists() or FREEZE.exists():
        raise FileExistsError(FREEZE)
    report, spec = verify(selection, model)
    camera, _card = Model.load(DEPLOY, expected=PRIOR, device="cpu")
    try:
        keep = KeepInk.attach(camera, _card)
        detector = camera.model.camera.reader.sign.checked.detector
        models = restore(report["sources"], report["order"])
        reader = Reader.load(ADDRESS, model)
        ready = time.perf_counter()
        answers = []
        clock = []
        print("ready", round(ready - started, 2))
        for chunk in groups(INPUT):
            marks, stats = batch(
                [i for _, i in chunk], camera, keep, detector, models, reader, len(answers)
            )
            for (digest, _), trace in zip(chunk, marks, strict=True):
                answers.append(dict(index=len(answers), file=digest, **trace))
            clock.append(stats)
            if len(clock) == 1 or len(clock) % 10 == 0:
                print(len(answers), round(time.perf_counter() - ready, 2), flush=True)
        if len(answers) != 7020 or verify(selection, model)[1] != spec:
            raise ValueError("Release changed")
        record = save_rows(LEDGER, answers)
        write(
            FREEZE,
            dict(
                inputs=spec,
                answers=record,
                n=len(answers),
                invocation=os.environ.get("INVOCATION_ID"),
                cost=clock,
                restore=ready - started,
                wall=time.perf_counter() - started,
                cpu=time.process_time(),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
        print("sealed", sha(FREEZE), record)
    finally:
        camera.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
