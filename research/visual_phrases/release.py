"""Keep six serving blocks and the physical vocabulary. Verify both final training histories."""

from __future__ import annotations
import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA
from equisymbol.phrase_system import System
from research.glyph_law.inputs import bounds, receipt
from research.train_stream_glance import signature
from research.question_change import paths as d

from . import initialize as init, prepare as p, train

OUT = p.PUBLIC / "release.json"
SHARED = p.PRIVATE / "shared.safetensors"
ARMS = init.ARMS
CODE = (
    *p.CODE,
    *train.CODE,
    "research/visual_phrases/release.py",
    "equisymbol/phrases.py",
    "equisymbol/phrase_system.py",
    "equisymbol/phrase_execution.py",
    "equisymbol/field.py",
    "equisymbol/field_system.py",
    "equisymbol/reading_session.py",
    "equisymbol/context_reader.py",
    "equisymbol/visual_language.py",
    "equisymbol/visual_cache.py",
    "equisymbol/open_page.py",
    "equisymbol/visual_features.py",
    "equisymbol/visual_moments.py",
    "equisymbol/alphabet_tiles.py",
    "equisymbol/uncertain_page.py",
    "equisymbol/page_flow.py",
    "equisymbol/alphabet_attention.py",
    "equisymbol/flow_planes.cpp",
    "equisymbol/flow_runs.cpp",
    "equisymbol/visual_runs.cpp",
    "equisymbol/visual_runs.py",
    "equisymbol/vision.py",
    "equisymbol/model.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_folio.py",
    "radial/ilm/pen.py",
    "radial/ilm/checkpoint.py",
    "radial/ilm/tokens.py",
)
LOCAL = Path(".local/stream-v1")
COMMON = dict(
    vision=(
        Path("evidence/stream-v1/visual-features/joint.safetensors"),
        "775e94b307d4267b1d217b0878a22687fb3cf7296993b1a1bd391f81b2ee970a",
    ),
    pen=(
        LOCAL / "page-encoder/writing/glyph-law/student/guided/writer.safetensors",
        "54feea16a25fb340540a3866f131e71f85b6e958206f06656c93fa6beeeee5f4",
    ),
    table=(
        LOCAL / "visual-language/optical.bin",
        "f14006294251b039424ecaf169d27338a7ca29775c584532f2271c4f3ef7a664",
    ),
)
PROJECTION = (
    LOCAL / "glyph-context/shared/weights.safetensors",
    "103c8c116d06dc40b4c26dfbd4a5c0234b45097d59cc239e893fb04f1da4b811",
)
PRINT = Path("models/glyph-stream")
SUPPORT = tuple(
    PRINT / f
    for f in (
        "bytes.json",
        "tiles/manifest.json",
        "tiles/palette.bin",
        "tiles/fonts-hanazono.LICENSE.txt",
        "tiles/fonts-noto-cjk.LICENSE.txt",
        "pen/paint.u8",
        "pen/unambiguous.i32",
    )
)


def header(arm):
    return train.paths(arm)[0] / "model.json"


def bindings(trial, bound, permuted):
    t = d.read(train.TRIAL, trial)
    ip = t["bindings"]["initial"]
    initial = d.read(init.OUT, ip)
    assert t["admitted"] and t["bindings"] == train.binding(ip)
    cp = t["bindings"]["course"]
    assert initial["bindings"] == init.bind(cp)
    info = d.read(p.REPORT, cp)
    assert d.digest(p.PUBLIC / "protocol.md") == p.PROTOCOL
    d.check(CAMERA, CAMERA_SHA)
    d.check(*PROJECTION)
    d.check(init.FILE, initial["state"])
    fitted = {}
    schedules = []
    logs = {}
    for arm, seal in zip(ARMS, (bound, permuted), strict=True):
        root, file = train.paths(arm)
        v = d.read(file, seal)
        assert v["job"] == dict(trial=trial, **t["checks"][arm]["job"])
        roster = v["job"]["data"]
        schedules.append(roster)
        assert len(roster["orders"]) == 3 and v["steps"] == roster["count"]
        assert v["export_check"]["logits_equal"] and v["inventory"] == initial["inventory"]
        d.check(root / "reader.safetensors", v["weights"])
        hist = d.read(root / "history.json", v["history"])
        assert v["steps"] % 3 == 0
        from types import SimpleNamespace

        lesson = SimpleNamespace(roster=roster, length=v["steps"] // 3, plan=range(v["steps"]))
        assert train.summarize(lesson, hist) == v["traversals"]
        assert all(x["questions"] == 335002 and x["pairs"] == 45842 for x in v["traversals"])
        fitted[arm] = dict(
            fit=seal,
            weights=v["weights"],
            signature=v["final"],
            assignment=initial["controls"][arm]["assignment"],
        )
        logs[arm] = v["history"]
    assert schedules[0] == schedules[1]
    assert fitted["bound"]["assignment"] != fitted["permuted"]["assignment"]
    return dict(
        protocol=p.PROTOCOL,
        course=cp,
        initial=ip,
        trial=trial,
        training=fitted,
        lexicon=info["private"]["lexicon.json"],
        projection=PROJECTION[1],
        histories=logs,
        inputs=[trial, bound, permuted],
        code={f: d.digest(f) for f in sorted(set(CODE))},
    )


def projected():
    return {
        k: v.contiguous()
        for k, v in load_file(str(d.check(*PROJECTION))).items()
        if k.startswith(("encoder.optical.", "names."))
    }


def files(arm, b):
    def item(path, digest):
        d.check(path, digest)
        return dict(
            sha256=digest, path=os.path.relpath(path, header(arm).parent), bytes=path.stat().st_size
        )

    root = header(arm).parent
    return dict(
        reader=item(root / "reader.safetensors", b["training"][arm]["weights"]),
        phrases=item(p.PRIVATE / "lexicon.json", b["lexicon"]),
        projection=item(SHARED, d.digest(SHARED)),
        **{k: item(*v) for k, v in COMMON.items()},
    )


def alphabet():
    return {str(k): dict(sha256=d.digest(k), bytes=k.stat().st_size) for k in SUPPORT}


def create(arm, b):
    file = header(arm)
    data = files(arm, b)
    net = System.assemble(**{k: (file.parent / v["path"], v["sha256"]) for k, v in data.items()})
    count = net.inventory()
    del net
    marks = alphabet()
    spec = dict(
        format="equisymbol.phrase.v1",
        eye=CAMERA_SHA,
        arm=arm,
        files=data,
        alphabet=marks,
        parameters=count["parameters"],
    )
    d.save(file, spec)
    pin = d.digest(file)
    since = perf_counter()
    net = System.load(file, pin)
    elapsed = perf_counter() - since
    assert signature(net.reader) == b["training"][arm]["signature"]
    assert init.digest(net.reader.book.codes) == b["training"][arm]["assignment"]
    assert count == net.inventory()
    pack = sum(x["bytes"] for x in data.values()) + CAMERA.stat().st_size + file.stat().st_size
    return dict(
        manifest=pin,
        inventory=count,
        cpu_restore=elapsed,
        assets=data,
        eye_bytes=CAMERA.stat().st_size,
        header_bytes=file.stat().st_size,
        model_bytes=pack,
        with_alphabet_and_fonts=pack + sum(x["bytes"] for x in marks.values()),
    )


def verify(pin):
    book = d.read(OUT, pin)
    b = book["bindings"]
    assert b == bindings(*b["inputs"])
    assert d.digest(SHARED) == book["shared"]
    for arm in ARMS:
        r = book["models"][arm]
        spec = d.read(header(arm), r["manifest"])
        assert spec["files"] == r["assets"] == files(arm, b)
        assert spec["alphabet"] == book["alphabet"] == alphabet()
        assert spec["arm"] == arm and spec["parameters"] == r["inventory"]["total"]
    return book


def restore(arm, book, device="cpu", capture=False):
    return System.load(header(arm), book["models"][arm]["manifest"], device=device, capture=capture)


def main(*args):
    t = perf_counter()
    root = bounds(10, False)
    assert __debug__ and torch.get_num_threads() == 1
    if any(x.exists() for x in (OUT, SHARED, *map(header, ARMS))):
        raise FileExistsError("Preserve the earlier release")
    b = bindings(*args)
    v = projected()
    save_file(v, str(SHARED))
    check = load_file(str(SHARED))
    assert set(check) == set(v) and all(torch.equal(v[k], check[k]) for k in v)
    reports = {a: create(a, b) for a in ARMS}
    assert reports["bound"]["inventory"] == reports["permuted"]["inventory"]
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    d.save(
        OUT, dict(bindings=b, models=reports, shared=d.digest(SHARED), alphabet=alphabet(), cost=cost)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
