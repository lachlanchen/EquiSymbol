"""A scorer for the published text and convex-hull rule, plus strict readback."""

from functools import lru_cache
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import subprocess
import sys

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from rapidfuzz.distance import Levenshtein

from . import edition, study as s
from .study import c


def package():
    return s.W / "packages"


@lru_cache(maxsize=1)
def converter():
    folder = package()
    if folder.is_dir():
        sys.path.insert(0, str(folder))
    from importlib.metadata import version
    import zhconv

    if (version("zhconv"), version("Levenshtein"), version("shapely")) != (
        "1.4.3",
        "0.27.1",
        "2.1.2",
    ):
        raise ValueError("Install the published scoring environment")
    return zhconv


@lru_cache(maxsize=65536)
def normal(text):
    return converter().convert(text.lower(), "zh-cn")


def spelling(out, gold):
    x = normal(out["text"])
    y = normal(gold)
    n = max(len(x), len(y))
    diff = Levenshtein.distance(x, y)
    exact = bool(x.strip() and x == y)
    return dict(
        tc=(1 - diff / n if n and 2 * diff < n else 0.0),
        strict=exact and out["complete"],
        equal=exact,
        empty=not bool(x.strip()),
        finished=out["complete"],
        stop=out["stop"],
        undefined=n == 0,
    )


def quad(box):
    a, b, x, y = map(int, box)
    assert a < x and b < y
    return [a, b, x, b, x, y, a, y]


def overlap(out, reference):
    p = np.array(quad(out)).reshape(4, 2)
    q = np.array(list(map(int, reference))).reshape(4, 2)
    a = Polygon(p).convex_hull
    b = Polygon(q).convex_hull
    if not a.intersects(b):
        return 0.0, 0.0
    common = a.intersection(b).area
    outer = MultiPoint(np.concatenate((p, q))).convex_hull.area
    return (float(common / outer) if outer else 0.0), float(
        common / (a.area + b.area - common)
    )


def grade(entry, target):
    scores = {}
    seen = {}
    for name, v in entry["arms"].items():
        box = tuple(v["box"])
        if box not in seen:
            seen[box] = overlap(box, target["evidence"])
        lc, ratio = seen[box]
        text = spelling(v, target["answer"])
        hit = lc >= 0.5
        scores[name] = dict(
            lc=lc,
            iou=ratio,
            hit=hit,
            iou_hit=ratio >= 0.5,
            **text,
            joint=hit and text["strict"],
            clc=text["tc"] if hit else 0.0,
        )
    return scores


def evaluate(gt, entries, arms, *, where=None):
    """Run the unmodified reference executable on each method as flat submission JSON."""
    root = where or s.W
    exe = edition.original("eval.py").absolute()
    env = os.environ.copy()
    if package().is_dir():
        env["PYTHONPATH"] = os.pathsep.join([str(package()), env.get("PYTHONPATH", "")])
    result = {}
    with TemporaryDirectory(dir=root) as temp:
        gtpath = Path(temp) / "questions.json"
        pd = Path(temp) / "responses.json"
        gpin = c.save(gtpath, gt)
        for name in arms:
            initial = perf_counter()
            preds = []
            both_empty = 0
            for x, y in zip(entries, gt, strict=True):
                a = x["arms"][name]
                preds.append(
                    dict(
                        question_id=y["question_id"],
                        answer=a["text"],
                        evidence=quad(a["box"]),
                    )
                )
                both_empty += not normal(a["text"]) and not normal(y["answer"])
            raw = c.orjson.dumps(preds)
            pd.write_bytes(raw)
            executed = subprocess.run(
                [
                    sys.executable,
                    str(exe),
                    "--gt_path",
                    str(gtpath),
                    "--pred_path",
                    str(pd),
                ],
                cwd=temp,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=480,
            )
            output = executed.stdout.decode("utf-8")
            h = re.search(r"'CLC':\s*(?:np\.float64\()?([0-9.eE+\-]+)\)?", output)
            if executed.returncode:
                if not (both_empty and b"ZeroDivisionError" in executed.stderr):
                    raise RuntimeError(
                        "Evaluator failed: "
                        + executed.stderr.decode(errors="replace")[-360:]
                    )
                clc = None
            else:
                if h is None or both_empty:
                    raise ArithmeticError("Unexpected score")
                clc = float(h.group(1))
                if not (math.isfinite(clc) and 0 <= clc <= 1):
                    raise ArithmeticError("Invalid official score")
            result[name] = dict(
                predictions=c.digest(raw),
                clc=clc,
                exit=executed.returncode,
                output=c.digest(executed.stdout),
                seconds=perf_counter() - initial,
                undefined=both_empty,
            )
            print("evaluation", name, len(preds), clc, flush=True)
    return dict(reference=gpin, script=edition.pins()["eval.py"], arms=result)
