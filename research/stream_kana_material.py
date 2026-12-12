"""Authenticated, evaluation-only release. No per-item labels enter fitting."""

from io import BytesIO
from urllib.parse import urlparse
import time
import numpy as np
import requests

from .stream_legend import sha, ROOT, EVIDENCE, read, write

SOURCE = "https://codh.rois.ac.jp/kmnist/dataset/k49/"
LOCAL = ROOT / "interleaved"
PUBLIC = EVIDENCE / "interleaved"
PLAN = PUBLIC / "plan.md"
RELEASE = PUBLIC / "kana.json"
FILES = {"imgs": ("k49-test-imgs.npz", 10971201), "labels": ("k49-test-labels.npz", 27450)}
N = 38547


def array(data):
    with np.load(BytesIO(data), allow_pickle=False) as values:
        if values.files != ["arr_0"]:
            raise ValueError("Unexpected NPZ layout")
        return values["arr_0"]


def verify(parts):
    x, y = parts["imgs"], parts["labels"]
    if x.shape != (N, 28, 28) or x.dtype != np.uint8 or y.shape != (N,) or y.dtype.kind not in "ui":
        raise ValueError("Unexpected release shape or type")
    if not np.array_equal(np.unique(y), np.arange(49)):
        raise ValueError("Missing Kuzushiji-49 class")
    return x, y


def prepare():
    if (
        RELEASE.exists()
        or sha(PLAN) != "b78f9932dc2786be134fd08b1e18f1381813dddc91eb7f054a831bb4a2507624"
    ):
        raise ValueError("Preserve original preregistration and release")
    t = time.monotonic()
    LOCAL.mkdir(parents=True, exist_ok=True)
    files = {}
    arrays = {}
    for tag, (suffix, count) in FILES.items():
        src = SOURCE + suffix
        page = LOCAL / suffix
        if not page.exists():
            r = requests.get(src, timeout=(10, 90))
            r.raise_for_status()
            if urlparse(r.url).netloc != urlparse(src).netloc or len(r.content) != count:
                raise ValueError("Unverified dataset location or length")
            a = array(r.content)
            with open(page, "xb") as fp:
                fp.write(r.content)
        else:
            if page.stat().st_size != count:
                raise ValueError("Changed original release")
            a = array(page.read_bytes())
        arrays[tag] = a
        files[tag] = dict(
            source=src, bytes=count, sha256=sha(page), shape=list(a.shape), dtype=str(a.dtype)
        )
    x, y = verify(arrays)
    write(
        RELEASE,
        dict(
            plan=sha(PLAN),
            loader=sha(__file__),
            files=files,
            rows=len(x),
            classes=len(np.unique(y)),
            scope="Evaluation only. No parameters, normalization or prompts inferred from these images.",
            credit="KMNIST Dataset by ROIS-DS Center for Open Data in the Humanities, adapted from Kuzushiji Dataset by National Institute of Japanese Literature and others",
            license="https://creativecommons.org/licenses/by-sa/4.0/",
            details="https://codh.rois.ac.jp/kmnist/index.html.en",
            seconds=time.monotonic() - t,
        ),
    )
    print(RELEASE, sha(RELEASE))


def test_only(pin):
    if not pin or sha(RELEASE) != pin:
        raise ValueError("Unverified evaluation release")
    h = read(RELEASE)
    if h["plan"] != sha(PLAN) or h["loader"] != sha(__file__):
        raise ValueError("Unexpected loader")
    parts = {}
    for tag, (file, n) in FILES.items():
        src = LOCAL / file
        if src.stat().st_size != n or sha(src) != h["files"][tag]["sha256"]:
            raise ValueError("Changed images or labels")
        parts[tag] = array(src.read_bytes())
    return verify(parts)


if __name__ == "__main__":
    prepare()
