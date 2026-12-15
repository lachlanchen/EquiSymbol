"""Fresh process checks on the shipped one-reference album and sample."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import resource
import sys
import os
import subprocess
import time
from radial.stream_folio import Folio
from radial.glyph_input import GlyphInput

ROOT = Path("models/glyph-stream/reading/stencils")
TRIAL = Path("evidence/stream-v1/ancient/recurrent/missing")
ALBUM = "f43c86b4f8e4c7620002f1409573c7dabbee977eafad82f53d18ecf63b30e127"


def sha(f):
    return sha256(Path(f).read_bytes()).hexdigest()


def dump(f, obj):
    f.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def check(directory):
    assert __debug__ and sha(TRIAL / "album.json") == ALBUM
    witness = json.loads((TRIAL / "album.json").read_bytes())
    for name, pin in witness["files"].items():
        assert sha(ROOT / name) == pin
    refs = Folio.join([(ROOT / "album.png").read_bytes()])
    questions = Folio.join([(ROOT / "sample.png").read_bytes()])
    assert len(refs) == 801 and len(questions) == 10
    assert questions.fingerprint == witness["queries"]
    primary = json.loads((ROOT / "large.json").read_bytes())
    freeze = TRIAL / "freeze.json"
    assert sha(TRIAL / "result.json") == witness["study"] == primary["study"]
    assert sha(freeze) == json.loads((TRIAL / "result.json").read_bytes())["freeze"]
    small = ROOT / "eye.bin"
    private = dict(
        primary,
        eye=sha(small),
        cutoff=json.loads(freeze.read_bytes())["methods"]["small"]["ratio-2"]["threshold"],
    )
    dump(directory / "trial.json", private)
    cases = {}
    for name, profile, opts in (
        ("large", ROOT / "large.json", []),
        ("small", directory / "trial.json", ["--eye", str(small), "--sha256", sha(small)]),
    ):
        out = directory / name
        command = [
            sys.executable,
            "-m",
            "radial.match_strokes",
            "--bank-frame",
            str(ROOT / "album.png"),
            "--query-frame",
            str(ROOT / "sample.png"),
            "--packet",
            "--output",
            str(out),
            "--profile",
            str(profile),
            *opts,
        ]
        start = time.perf_counter()
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            ),
        )
        elapsed = time.perf_counter() - start
        details = json.loads((out / "result.json").read_bytes())
        assert details["entries"] == 801 and details["bank_sha256"] == refs.fingerprint
        assert details["reading"]["text"] is None and details["policy"] == "profile"
        decoded = Folio.join([p.read_bytes() for p in sorted(out.glob("answer-*.png"))])
        expected = witness["primary"][name]
        assert [r["address"] for r in details["positions"]] == expected
        wire = (out / "addresses.bin").read_bytes()
        assert len(wire) == 8 * len(expected)
        # 1,024 words use the low and high rows of a 32-wide sign table.
        for i, (digit, cell) in enumerate(zip(expected, decoded.cells, strict=True)):
            for j, d in enumerate(divmod(digit, 32)):
                code = sum(((k & d).bit_count() & 1) << (31 - k) for k in range(32))
                start_at = 8 * i + 4 * j
                assert wire[start_at : start_at + 4] == code.to_bytes(4, "big")
            assert cell == (questions.cells[i] if digit == len(refs) else refs.cells[digit])
        assert decoded.fingerprint == details["answer_sha256"]
        engine = GlyphInput(device="cpu")
        for what, wanted in (
            ("answer", decoded),
            ("query", questions),
            ("nearest", refs.take([r["nearest"] for r in details["positions"]])),
        ):
            for ext in (".eqg", ".html"):
                assert engine.unpack((out / (what + ext)).read_bytes()) == wanted
        cases[name] = dict(
            eye=details["eye"],
            archive=details["answer_sha256"],
            policy_release=name == "large",
            addresses=expected,
            parameters=details["parameters"],
            wall=elapsed,
            stages=details["seconds"],
            sha256={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "result.json"},
        )
    return dict(
        checker=sha(__file__),
        cli=sha("radial/match_strokes.py"),
        source=ALBUM,
        columns=["original", "light"],
        replays=cases,
        children_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    target = Path(sys.argv[1])
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory() as d:
        record = check(Path(d))
    dump(target, record)
    print(sha(target), [v["wall"] for v in record["replays"].values()])
