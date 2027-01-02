"""A frozen change policy and its two controls trained from one feature table."""

import sys
import numpy as np
from equisymbol.mixed_quotes.choice import POLICIES, contrast, Weight
from . import observe, course, study as s, learn
from .study import c


def stack(items, values, mode):
    segments = []
    target = []
    start = 0
    for item in items:
        width = len(item["positions"])
        stop = start + width
        assert (
            sum(1 for t in item["targets"] if t == 0) == 1 and len(item["targets"]) == 2
        )
        for side in (0, 1):
            x = values[start:stop, side].transpose(1, 0, 2)
            segments.append(contrast(x, mode))
            target.append(item["targets"][side])
        start = stop
    assert start == len(values)
    return segments, target


def load(doc, name):
    key = name + ".npz"
    return Weight.load(s.file(doc, key), doc["files"][key])


def main(pin):
    t, b = s.begin(
        "fit", *observe.CODE, s.R / "fit.py", c.check(s.path("observe"), pin)
    )
    observed = s.read("observe", pin)
    course_ = s.read("teach", observed["teach"])
    data = np.load(s.file(observed, observe.ARRAY), mmap_mode="r", allow_pickle=False)
    assert list(data.shape) == observed["shape"]
    items = list(s.rows(course_, course.EXAMPLES))
    files = {}
    training = {}
    for mode in POLICIES:
        x, tags = stack(items, data, mode)
        gate, summary = learn.Fit(x, tags).fit()
        correct = sum(
            int(np.argmax(np.r_[0.0, gate.raw(a)]) == j)
            for a, j in zip(x, tags, strict=True)
        )
        key = mode + ".npz"
        files[key] = c.install(s.W / key, gate.save)
        again = load(dict(files=files), mode)
        assert np.array_equal(gate.w, again.w)
        training[mode] = dict(summary, fit_correct=correct)
        print(mode, correct, len(x), summary["gradient"], flush=True)
    s.finish(
        "fit",
        t,
        b,
        observe=pin,
        teach=observed["teach"],
        source=course_["source"],
        files=files,
        training=training,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
