"""Only the rendering condition supervises the ridge. Never pass answers."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from collections import Counter
import sys
import numpy as np
from PIL import Image
from research.twin_print import pairs, draw, study as twin
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import page_rhythm as layout
from . import study as s


def degrade(im, scale):
    w, h = (max(1, round(n * scale)) for n in im.size)
    paper = np.asarray(im.convert("L").resize((w, h), Image.Resampling.LANCZOS))
    light = np.linspace(0.77, 0.96, w)
    arr = np.rint((paper * 0.91 + 20) * light).astype(np.uint8)
    with BytesIO() as fd:
        Image.fromarray(arr).save(fd, format="JPEG", quality=72)
        fd.seek(0)
        with Image.open(fd) as shot:
            return shot.convert("RGB")


def ridge(rows, classes):
    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(classes, dtype=np.float64)
    if X.shape != (len(y), layout.SIZE) or set(y) != {-1.0, 1.0}:
        raise ValueError("Both labels and complete features required")
    weights = np.where(y > 0, 0.5 / (y > 0).sum(), 0.5 / (y < 0).sum())
    centre = X.mean(0)
    std = np.maximum(X.std(0), 1e-8)
    Z = np.column_stack(((X - centre) / std, np.ones(len(y))))
    A = Z.T * weights
    gram = A @ Z
    gram[:-1, :-1] += np.eye(layout.SIZE) * 0.01
    coef = np.linalg.solve(gram, A @ y)
    pred = Z @ coef
    residual = float(np.max(np.abs(gram @ coef - A @ y)))
    assert residual < 1e-9
    model = layout.Model(
        tuple(centre.tolist()),
        tuple(std.tolist()),
        tuple(coef[:-1].tolist()),
        float(coef[-1]),
    )
    return model, dict(
        residual=residual,
        weighted_mse=float(weights @ ((y - pred) ** 2)),
        penalty=0.01 * float(coef[:-1] @ coef[:-1]),
        condition=float(np.linalg.cond(gram)),
    )


def main(pin):
    t = s.begin("fit")
    bound = s.bind(
        s.R / "fit.py",
        c.M / "page_rhythm.py",
        c.M / "page_phase.py",
        twin.R / "pairs.py",
        twin.R / "draw.py",
        twin.R / "study.py",
        twin.path("pairs"),
        draw.FONT,
        s.A / "proof.json",
        "research/formal/PageRhythm.lean",
    )
    info = twin.read("pairs", pin)
    assert info["fitting"] == 649
    positions = []
    trace = sha256()
    for i, row in enumerate(
        c.consume(pairs.FITTING, info["files"][pairs.FITTING.name])
    ):
        for j, record in enumerate(row["examples"]):
            scale = (0.80, 1.11, 0.92, 1.20)[(i * 2 + j) % 4]
            for face in draw.LAYOUTS:
                page = draw.page(row["passage"], record["question"], face)
                for damage, img in (
                    ("original", page),
                    ("changed", degrade(page, scale)),
                ):
                    trace.update(bytes.fromhex(layout.page_phase._sha(img)))
                    for rotated, photo in (
                        (False, img),
                        (True, img.transpose(Image.Transpose.TRANSPOSE)),
                    ):
                        target = 1 if not rotated and face == "fixed_cells" else -1
                        features, _ = layout.analyse(photo)
                        label = "/".join(
                            (face, damage, "transpose" if rotated else "horizontal")
                        )
                        positions.append((label, features, target))
        if (i + 1) % 100 == 0:
            print(i + 1, "articles", flush=True)
    assert len(positions) == 10384 and i == 648
    labels, features, y = zip(*positions)
    model, fit = ridge(features, y)
    exam = Counter()
    for label, row, target in positions:
        exam[label, "total"] += 1
        exam[label, "positive"] += int(model.score(row) > 0)
    result = {
        k: {name: exam[k, name] for name in ("total", "positive")}
        for k in sorted(set(labels))
    }
    sha = c.save(s.MODEL, asdict(model))
    assert layout.Model.load(s.MODEL, sha) == model
    s.publish(
        "fit",
        t,
        bound,
        pairs=pin,
        images=trace.hexdigest(),
        layout=sha,
        bytes=s.MODEL.stat().st_size,
        features=sha256(np.array(features, dtype="<f8").tobytes()).hexdigest(),
        fit=fit,
        dimensions=layout.SIZE,
        counts=result,
        orientations=["scan_columns", "scan_rows", "joint"],
        pitch_units="pixels",
        decision="positive horizontal grid",
        cases=len(positions),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
