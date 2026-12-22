"""Independent small readers. This executable never opens the large reader's replies."""

from time import perf_counter_ns as now
from zipfile import ZipFile
import sys
import cv2
import numpy as np
import torch
from equisymbol.visual_dialogue import (
    binding_eyes as eye,
    binding_readout as choose,
    ink,
    surround_reading as context,
)
from research.reading_field import study as gpu
from research.surround_reading import fit as new, study as extra
from research.word_binding import fit as old
from . import frame, source, edition, study as s
from .study import c

PATH = s.W / "small"
BASE = "99814687253059e9ff679e397d454bdb794db0f8d556909346ebb40c06d5ef4d"
ARMS = ("binding", "selection", "separation")


def count(model):
    return sum(x.numel() for x in model.parameters())


def restore(base, fit, device):
    if base != BASE:
        raise ValueError("Wrong family")
    small, _, original = old.read(base, device)
    models, _, second = new.restore(fit, device)
    choice = models[extra.SEEDS[0]]["separation"]
    models = {k: small[k] for k in ARMS[:2]} | {"separation": choice}
    local = eye.Optics.load(device=device)
    scene = context.load(device)
    parts = [
        extra.selector(extra.SEEDS[0], "separation"),
        extra.R / "fit.py",
        old.s.R / "fit.py",
        s.R / "small.py",
        c.M / "binding_readout.py",
        c.M / "binding_eyes.py",
        c.M / "surround_reading.py",
        c.M / "word_binding.py",
        c.M / "search_ink.py",
        c.M / "glyph_query.py",
        c.M / "word_vision.py",
        "research/reading_field/study.py",
    ]
    b = original | second | c.pins(parts)
    sizes = dict(
        detector=count(local.detector),
        matcher=count(local.matcher),
        context=count(scene),
        **{k: count(v) for k, v in models.items()},
    )
    deployed = {
        arm: sizes[arm]
        + sizes["detector"]
        + sizes["matcher"]
        + (sizes["context"] if arm == "separation" else 0)
        for arm in models
    }
    return (local, models, scene), b, dict(parts=sizes, each=deployed)


@torch.inference_mode()
def predict(system, photo, row):
    optical, models, net = system
    t = now()
    pic = frame.Prints(photo)
    sheet = optical.inspect(pic.page)
    n = len(sheet.boxes)
    prompt = source.ask(row["question"], True).picture()
    assert ink.visual_hash(prompt) == row["compact"]
    q = optical.inquire(prompt)
    batch = choose.request(sheet, q, optical.device)
    start = now()
    ns = {"optical": start - t}
    scores = {}
    answer = {}
    for arm in ARMS:
        when = now()
        if arm == "separation":
            patch = context.grid(net, context.image(pic.page)[None])
            flag = context.context(patch, batch[0])
            values = models[arm](*batch, flag)[0, :n].double().cpu().numpy()
        else:
            values = choose.select(models[arm], batch, n)
        assert values.shape == (n,) and np.isfinite(values).all()
        scores[arm] = values.tolist()
        ix = int(values.argmax())
        codes = sheet.spell[ix].tolist()
        text, stop = eye.reading(codes)
        answer[arm] = dict(
            choice=ix, spell=codes, text=text, stop=stop, **pic.take(sheet.boxes[ix])
        )
        ns[arm] = now() - when
    ns["all"] = now() - t
    return dict(
        **frame.record(row),
        input=row["compact"],
        windows=q.boxes,
        count=q.count,
        view=pic.page.size,
        question=c.digest(q.codes.tobytes()),
        photograph=c.digest(sheet.codes.tobytes()),
        boxes=sheet.boxes.tolist(),
        confidence=sheet.confidence.tolist(),
        scores=scores,
        readings=sheet.spell.tolist(),
        arms=answer,
        ns=ns,
    )


def main(projection, method, base, surround):
    t = s.begin("small", True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows, _, b = source.rows(projection)
    photos = edition.original("test.zip")
    status = {}
    with gpu.device(status) as device, ZipFile(photos) as archive:
        system, more, sizes = restore(base, surround, device)
        b = b | frame.bind(method) | more

        def act(i, z, seen):
            return predict(system, source.photo(archive, rows[i]), rows[i])

        doc = frame.chunks(PATH, rows, b, act)
        torch.cuda.synchronize()
    timing = frame.timing(PATH, rows, doc | {"bindings": b})
    s.publish(
        "small",
        t,
        b,
        projection=projection,
        method=method,
        base=base,
        surround=surround,
        seed=extra.SEEDS[0],
        parameters=sizes,
        gpu=status,
        timing=timing,
        scene=context.FILES,
        tasks=ARMS,
        **doc,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
