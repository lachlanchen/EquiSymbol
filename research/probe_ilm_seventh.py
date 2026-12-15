"""Compare a fresh external Python process in each code tree. Never load examples as answers."""

import json
from pathlib import Path
from hashlib import sha256
import site
import sys
from contextlib import redirect_stdout
from io import StringIO


ROOT = Path(sys.argv[1]).resolve()
TREE = Path(sys.argv[2]).resolve()
DATA = Path(sys.argv[3]).resolve()
assert sys.flags.isolated and not Path.cwd().is_relative_to(TREE)
sys.path[:0] = [str(ROOT), site.getusersitepackages()]
violations = []


def guard(k, args):
    if k == "open" and isinstance(args[0], str) and ROOT != TREE:
        if Path(args[0]).resolve().is_relative_to(TREE):
            violations.append("tree")
            raise RuntimeError("Source tree opened during installed check")
    if k == "socket.connect":
        violations.append("network")
        raise RuntimeError("Unexpected network access")


sys.addaudithook(guard)
from equisymbol.stream import INDEX_SHA, main, unpack  # noqa: E402
from equisymbol.pipeline import Pipeline  # noqa: E402
from equisymbol.vision import VisualInput  # noqa: E402
from equisymbol import Pieces  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.set_num_threads(1)


def digest(s):
    return sha256(s).hexdigest()


def cli(tag, *args):
    folder = Path.cwd() / tag
    with redirect_stdout(StringIO()) as f:
        main([str(a) for a in args] + ["--output", str(folder)])
    r = json.loads(f.getvalue())
    assert r == json.loads((folder / "result.json").read_bytes())
    hashes = {k: digest((folder / k).read_bytes()) for k in r["files"]}
    assert hashes == r["files"]
    if "answer" in r:
        a = r["answer"]
        assert len(a["origins"]) == a["length"]
        if a["length"]:
            x = unpack((folder / "answer.html").read_bytes())
            assert x.fingerprint == a["visual"] and [g.digest for g in x.cells] == [
                v["emitted"] for v in a["origins"]
            ]
    return r


def check():
    x = json.loads((DATA / "questions.json").read_text())
    index = DATA / "press.safetensors"
    assert digest(index.read_bytes()) == INDEX_SHA
    pipe = Pipeline(layer=VisualInput(index=(index, INDEX_SHA)))
    a = pipe.read(x["ask"], x["passage"])
    variants = {}

    def capture(label, *args):
        r = cli(label, *args)
        summary = dict(
            result=digest((Path(label) / "result.json").read_bytes()),
            question=r["question"]["visual"],
            status=r.get("status"),
            source=r.get("source", {}).get("visual"),
            answer=r.get("answer", {}).get("visual"),
            stop=r.get("answer", {}).get("stop"),
            count=r.get("answer", {}).get("length"),
            original=r.get("answer", {}).get("evidence"),
        )
        variants[label] = summary
        return r

    seq = ["--question", x["ask"], "--source", x["passage"]]
    first = capture("text", "read", *seq)
    assert first["answer"]["visual"] == a.visual.fingerprint
    second = capture(
        "typed",
        "read",
        "--question-tokens",
        json.dumps(x["tokens"]),
        "--source-ink",
        "text/source.html",
        "--pictures-only",
    )
    assert second["answer"]["visual"] == first["answer"]["visual"]
    assert "projection" not in second["answer"]
    edited = capture("edited", "read", *seq, "--edit-source", "0=L")
    assert edited["source"]["changes"] == [0]
    capture("mask", "predict", *seq, "--sites", "0", "--reveal")
    features = load_file("mask/states.safetensors")
    state = pipe.inspect(x["ask"], x["passage"], [0], reveal=True)
    assert torch.equal(features["prediction"], state.prediction.values)
    assert torch.equal(features["diagnostic"], state.reference.values)
    assert torch.equal(features["erased"], state.erased.values)
    print_args = ["--question-image", DATA / "ask.png", "--source-image", DATA / "passage.png"]
    phot = capture("camera", "read", *print_args, "--index", index)
    bare = capture("no-index", "read", *print_args)
    assert phot["source"]["boxes"] and phot["question"]["boxes"]
    assert bare["answer"] == phot["answer"]
    assert all("box" in o["location"] for o in phot["answer"]["origins"])
    mark = Image.new("RGB", (7, 9), (1, 77, 170))
    mark.save("mark.png")
    mixed = capture(
        "mixed",
        "prepare",
        "--question-tokens",
        json.dumps(x["tokens"]),
        "--question-mark",
        "mark.png",
        "--question",
        "日",
        "--source-ink",
        "text/answer.html",
    )
    s = pipe.prepare(
        Pieces.native(x["tokens"]), unpack(Path("mixed/question.html").read_bytes()).cells[-2], "日"
    )
    assert s.working.fingerprint == mixed["question"]["visual"]
    assert s.working.cells[-2].rgba == mark.convert("RGBA").tobytes()
    assert mixed["source"]["visual"] == a.visual.fingerprint
    capture("small", "write", "--question", x["translate"], "--maximum", 12)
    capture("translation", "write", "--question", x["translate"], "--feedback", DATA / "export")
    for layer in ("small", "full"):
        record = capture(
            "book-" + layer,
            "consult",
            "--question",
            x["book"],
            "--dictionary",
            DATA / "library",
            "--feedback",
            DATA / "export",
            "--correction",
            layer,
        )
        assert record["status"] == "generated"
    missing = capture("missing", "consult", "--question", x["absent"], "--dictionary", DATA / "library")
    assert missing["status"] == "absent" and "answer" not in missing
    with redirect_stdout(StringIO()):
        from contextlib import redirect_stderr

        with redirect_stderr(StringIO()):
            try:
                main(["prepare", "--question", "a", "--edit-question", "1=b", "--output", "failed"])
            except SystemExit as e:
                assert e.code == 2 and not Path("failed").exists()
            else:
                raise AssertionError("Invalid edit succeeded")
    assert not violations
    return dict(
        variants=variants,
        invalid=True,
        forbidden=violations,
        camera=phot["source"]["observed"],
        question=phot["question"]["observed"],
        vectors={k: digest(v.numpy().tobytes()) for k, v in features.items()},
    )


print(json.dumps(check(), sort_keys=True, allow_nan=False))
