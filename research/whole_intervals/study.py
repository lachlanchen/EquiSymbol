"""Inputs for the interval competition. The text vocabulary table is used at fit only."""

from pathlib import Path
from research.ink_span import study as s
from research.visual_dialogue import common as c
from research.unseen_exams import source as source

R = Path("research/whole_intervals")
A = c.BASE / "whole-intervals"
W = c.HOME / "whole-intervals"
RAW = Path("../ImagizedLanguageModel/data/raw")
RULE = "57a9e8d42a788cf8ef8180a760b5223ce1c57be65f63d4cdc8ef79bcefc4715e"
SEED = 512048
SPLIT = (
    "0b5d662a77f169e089b9931a9d1a8ac4d24bbff568a714bab01623ba828acfe9",
    "31b5b2f5148e950091d948be20991aa1f86813dd0b1b337bc26dfba3f2c22ebe",
)
OPTICS = "ea9ebf266c2b2185d7bd2aa4265067195f61894b53e99dfcc3a55b39071e84a8"
RELEASE = "9e190b7d0f52fa74f503eee54d1b0214c27f2d54"
ORIGIN = "hfl/chinese-pert-base-mrc"
ROOT = (
    Path.home()
    / ".cache/huggingface/hub/models--hfl--chinese-pert-base-mrc/snapshots"
    / RELEASE
)
PERT = {
    "pytorch_model.bin": "eb8ddacf9195828d08d83b70b48b108ef6a941d33c464bcf5d5184f4b9e42047",
    "config.json": "b1219c8feb6e9a30379eecf7e09f90526415c4fd555139c8aab2022c3082c61b",
    "vocab.txt": "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
    "README.md": "32ae06d4faa4f404859de81a54c29a66886d65843b414108c4adeb9f301424fe",
}
EXTRA = {
    RAW
    / "cmrc2018/cmrc2018_train.json": "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
    RAW
    / "drcd/DRCD_training.json": "5e6268091ab98f0bb858f03c77fba85e23b31e49a91638e4f22d0d8ec703f79a",
}
ARMS = ("point", "whole")


def path(k):
    return A / (k + ".json")


def begin(k, *paths, gpu=False):
    assert not path(k).exists()
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "pairs-" + k,
        R / "study.py",
        R / "__init__.py",
        A / "protocol.md",
        *paths,
        gpu=gpu,
    )


def emit(k, t, b, **kw):
    c.verify(b)
    print(
        k, c.save(path(k), dict(stage=k, cost=c.cost(t), bindings=b, **kw)), flush=True
    )


def read(k, h):
    assert isinstance(h, str) and len(h) == 64
    a = c.read(path(k), h)
    assert a["stage"] == k and a["bindings"][str(A / "protocol.md")] == RULE
    c.verify(a["bindings"])
    return a


def assets():
    assert PERT["vocab.txt"] == s.CKIP["vocab.txt"]
    return {str(c.check(ROOT / k, h)): h for k, h in PERT.items()}


def acquire():
    from huggingface_hub import hf_hub_download

    for k, h in PERT.items():
        file = hf_hub_download(ORIGIN, k, revision=RELEASE)
        c.check(Path(file), h)
    assets()


if __name__ == "__main__":
    acquire()
