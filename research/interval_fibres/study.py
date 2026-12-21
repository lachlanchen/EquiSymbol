"""Fixed source identities and phase boundaries for conservative quotation."""

from pathlib import Path
import os
from research.visual_dialogue import common as c

A = Path("evidence/stream-v1/interval-fibres")
R = Path("research/interval_fibres")
W = Path.home() / ".cache/equisymbol/interval-fibres"
P = Path("equisymbol")
SEED = 1200441
PHASES = ("transfer", "trial", "fit", "emit", "seal", "result", "recount", "product")
ARMS = ("conserve", "flat", "remove", "add", "prior", "deep")
PINS = {
    "evidence/stream-v1/interval-fibres/protocol.md": "4f0575e6d633cb25daad5747df1e8e0a5dc626b505bb0b4af47891ff56b00f65",
    "evidence/stream-v1/interval-fibres/theory.md": "6bf5ed682625764b37f0fc8635ed25479b235ed42c16c767942d8da82f3336e2",
    "evidence/stream-v1/interval-fibres/proof.json": "52d6020fc4166bf819c88d76e42b859bca2fca84678a3f75868163105a6d5264",
    "evidence/stream-v1/interval-fibres/method.md": "6d52c7da94e763ec57d608f97dcdc155737b25cb187dae22d0c3a611ac114c1c",
    "evidence/stream-v1/visual-phrases/initial.json": "d00e4d0cca5b948a055de42caa6766510fd982c2c75a3ec60c387ab3d3cca053",
    "evidence/stream-v1/visual-phrases/course.json": "ccd38354a63172a751a92ea16569ee51d82ba139c0933082bfdd6b275dfaf642",
    "evidence/stream-v1/evidence-geometry/deep.json": "cd2e03c20918655928000e3d66bbe161509299d36209b64153b9071bbc4b468f",
    "evidence/stream-v1/evidence-geometry/result.json": "61e74b636d3abfae20b8b165fe8b0aa3aab19f588e60121e69cc01041e992fe5",
    "evidence/stream-v1/evidence-geometry/release.json": "e6cae33ad54cf7efcd3b33b104993a0d1ac26dfa4da30e8baacf7d4314e58314",
    "evidence/stream-v1/evidence-geometry/requests.json": "ed368ff9294957aa29aa3083d97679a3229beace642a22ab43f90d5beb79d79d",
    "evidence/stream-v1/evidence-geometry/stability.json": "ee0fce3a972cd16f578c3901db40d3c777c2c52e8900bc475588de4d2ebe1689",
}
INITIAL = PINS["evidence/stream-v1/visual-phrases/initial.json"]
COURSE = PINS["evidence/stream-v1/visual-phrases/course.json"]
STOCK = Path(".local/stream-v1/visual-phrases")


def path(stage):
    if stage not in PHASES:
        raise ValueError(stage)
    return A / (stage + ".json")


def start(stage, cpu=False):
    t = c.start()
    if cpu and os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Unexpected GPU")
    if path(stage).exists():
        raise FileExistsError(stage)
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.verify(PINS)
    return t


def bind(*extra):
    return PINS | c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/formal/IntervalFibres.lean",
            "research/visual_dialogue/common.py",
            "research/visual_phrases/learning.py",
            "research/visual_phrases/initialize.py",
            "research/visual_phrases/prepare.py",
            "research/question_change/paths.py",
            "research/reading_transfer/batches.py",
            "research/reading_transfer/interaction.py",
            "research/evidence_geometry/learning.py",
            "radial/stream_image_pointer.py",
            P / "phrase_runs.py",
            P / "phrase_runs.cpp",
            P / "phrase_reader.py",
            P / "run_prior.py",
            P / "interval_fibres.py",
            *extra,
        ]
    )


def save(stage, start, b, **items):
    c.verify(b)
    f = path(stage)
    h = c.save(f, dict(stage=stage, cost=c.cost(start), bindings=b, **items))
    f.chmod(0o644)
    print(stage, h, round(c.cost(start)["wall_s"], 3), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("External seal required")
    f = path(stage)
    v = c.read(f, pin)
    if v["stage"] != stage or not PINS.items() <= v["bindings"].items():
        raise ValueError("Stage")
    c.verify(v["bindings"])
    return v, v["bindings"] | {str(f): pin}
