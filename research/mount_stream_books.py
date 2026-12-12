"""Assemble a path-only deployment descriptor without copying any source pictures."""

from pathlib import Path
import hashlib
import json

PUBLIC = Path("evidence/stream-v1/book-plates")
LOCAL = Path(".local/stream-v1/book-plates")
OUT = PUBLIC / "mount.json"
BINDINGS = {
    PUBLIC / "fit.json": "061495cc0214ee445c1bea5546db91a1f2c1e77a4375ac82827d161e8f018518",
    PUBLIC / "routing/fit.json": "877ecd64e43ae1185c4dea48f6dbc34c7fa724d92761c49d5e280b0ffc0cd038",
    PUBLIC / "subject/fit.json": "abe7e176d15defb30fb891adfa20638d863ca1f3fcd03d7ca2273f73ef8d338a",
    PUBLIC / "stages/fit.json": "14b5d908b6af9f5a3b78cbd73010945529c1703f842b3fcf3d47eb550304a0d2",
    PUBLIC
    / "stages/open/settings.json": "343824a61ca31a034758f79eb9caaff7b1fcdc5a71af6b8bdfa9143c4e0cda8a",
    PUBLIC
    / "stages/agreement/result.json": "6703a25390523c6b13fbedc4f401eadfd608653da9f321286a3efbfc34c4a823",
}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def issue():
    records = []
    for p, k in BINDINGS.items():
        if digest(p) != k:
            raise ValueError(p)
        records.append(json.loads(p.read_bytes()))
    sensor, gate, col, caption, setting, result = records
    label = caption["caption"]
    shelf = {k: label[k] for k in ("labels", "threshold", "mode", "model")}

    def pair(p, h):
        if digest(p) != h:
            raise ValueError(p)
        return dict(file=str(p), sha256=h)

    assets = dict(
        route=pair(PUBLIC / "routing/gate.npz", gate["model"]),
        sensor=pair(LOCAL / "sensor/reader.json", sensor["card"]),
        detector=pair(LOCAL / "sensor/reader.safetensors", sensor["weight"]),
        subject=pair(PUBLIC / "subject/model.json", col["model"]),
        caption=pair(LOCAL / "stages/caption.safetensors", shelf["model"]),
        letters=pair(
            PUBLIC / "stages/open/settings.json", BINDINGS[PUBLIC / "stages/open/settings.json"]
        ),
    )
    return dict(
        version="illustrations/1",
        assets=assets,
        caption=shelf,
        sizes={k: Path(p["file"]).stat().st_size for k, p in assets.items()},
        fits={str(p): k for p, k in BINDINGS.items()},
    )


if __name__ == "__main__":
    text = json.dumps(issue(), ensure_ascii=False, indent=2) + "\n"
    if OUT.exists() and OUT.read_bytes() != text.encode():
        raise FileExistsError(OUT)
    if not OUT.exists():
        OUT.write_text(text)
    print(digest(OUT))
