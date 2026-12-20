"""Download publisher files once and authenticate against the pinned repositories."""

from pathlib import Path
from hashlib import sha1, sha256
import json
from urllib.request import urlopen

E = Path("evidence/stream-v1/print-reading")
D = Path(".local/stream-v1/print-reading")
RULE = "debf25363552ff82f2b69a34a3c393e86c4377ee9dd777e74c4741aa3c0c39a6"
FILES = {
    "en": [
        "https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
        419088,
        "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    ],
    "zh": [
        "https://raw.githubusercontent.com/Chenny0808/ape210k/52c52ebb517fdcd3dc69e908cc45f8bb0a121094/data/test.ape.json",
        1954512,
        "43a02df470c702b41c1a98b86e78eb9c76258265",
    ],
    "science": [
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet",
        346257,
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    ],
}


def check(data, key):
    url, size, expected = FILES[key]
    digest = sha256(data).hexdigest()
    found = (
        sha1(f"blob {size}\0".encode() + data).hexdigest()
        if len(expected) == 40
        else digest
    )
    if len(data) != size or found != expected:
        raise ValueError(f"Original publisher bytes do not match for {key}")
    return dict(size=size, source=url, sha256=digest, original=expected)


def location(key):
    return D / "data" / (key + (".json" if key == "zh" else ".parquet"))


def restore():
    receipt = json.loads((E / "publishers.json").read_bytes())
    for key in FILES:
        assert check(location(key).read_bytes(), key) == receipt[key]
    return receipt


def fetch():
    assert sha256((E / "protocol.md").read_bytes()).hexdigest() == RULE
    dest = E / "publishers.json"
    if dest.exists():
        raise FileExistsError(dest)
    records = dict(protocol=RULE)
    for key, (url, size, _) in FILES.items():
        file = location(key)
        if file.exists():
            data = file.read_bytes()
        else:
            with urlopen(url, timeout=50) as response:
                data = response.read(size + 1)
            check(data, key)
            file.parent.mkdir(exist_ok=True, parents=True)
            with file.open("xb") as w:
                w.write(data)
        records[key] = check(data, key)
        print(key, len(data), records[key]["sha256"])
    with dest.open("x") as w:
        json.dump(records, w, sort_keys=True, indent=2)
    assert restore() == records


if __name__ == "__main__":
    fetch()
