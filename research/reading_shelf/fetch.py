"""Fetch only pinned numeric weights, tokenizer files and configuration.

This program sends requests for the public checkpoint. It never sends a
document or a question. The embedding process itself runs offline.
"""

import json
import os
from hashlib import sha256, sha1
from pathlib import Path
from time import sleep

MODEL = "Qwen/Qwen3-VL-Embedding-2B"
REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
ROOT = Path(".local/stream-v1/reading-shelf") / REVISION
FILES = {
    "added_tokens.json": [707, "b54f9135e44c1e81047e8d05cb027af8bc039eed"],
    "chat_template.jinja": [5519, "a0b161f8af53a32ce7e659103babce500990a863"],
    "config.json": [1570, "e426469143f8255335f039fa32c959584558d1cc"],
    "merges.txt": [1671853, "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"],
    "model.safetensors": [
        4255140312,
        "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1",
    ],
    "preprocessor_config.json": [783, "0dfe4c69669474dcbc3a9cb2880759b51c888973"],
    "special_tokens_map.json": [613, "ac23c0aaa2434523c494330aeb79c58395378103"],
    "tokenizer.json": [
        11423705,
        "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    ],
    "tokenizer_config.json": [5404, "1d4fba2de0e94e8f97e08927cfb7d084160c2880"],
    "video_preprocessor_config.json": [817, "e32b1d90356f74457edbfca27aa1e121dab7cdc7"],
    "vocab.json": [2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"],
}
TOTAL = sum(x[0] for x in FILES.values())


def check(path, spec):
    size, digest = spec
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError("Missing or changed checkpoint file " + path.name)
    h = sha256()
    git = sha1(f"blob {size}\0".encode()) if len(digest) == 40 else None
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(data)
            if git:
                git.update(data)
    if (git or h).hexdigest() != digest:
        raise ValueError("Mismatch for " + path.name)
    return h.hexdigest()


def verify():
    return {key: check(ROOT / key, v) for key, v in FILES.items()}


def fetch(name):
    import requests

    item = FILES[name]
    final = ROOT / name
    part = final.with_suffix(final.suffix + ".partial")
    if final.exists():
        return check(final, item)
    if part.is_symlink():
        raise ValueError("Invalid partial file")
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
    for attempt in range(5):
        at = part.stat().st_size if part.exists() else 0
        if at == item[0]:
            break
        if at > item[0]:
            raise ValueError("Oversized partial file")
        try:
            with requests.get(
                url,
                stream=True,
                timeout=(20, 65),
                headers={"Accept-Encoding": "identity", "Range": f"bytes={at}-"},
            ) as r:
                r.raise_for_status()
                ok = (
                    r.status_code == 206
                    and r.headers.get("Content-Range")
                    == f"bytes {at}-{item[0]-1}/{item[0]}"
                )
                if not (ok or (at == 0 and r.status_code == 200)):
                    raise ValueError("Unexpected download range")
                with part.open("ab") as f:
                    for data in r.iter_content(1024**2):
                        if f.tell() + len(data) > item[0]:
                            raise ValueError("Invalid size")
                        f.write(data)
                        if name.endswith("safetensors") and f.tell() % (
                            256 << 20
                        ) < len(data):
                            print(f.tell(), "/", item[0], flush=True)
                    f.flush()
                    os.fsync(f.fileno())
        except requests.RequestException as exc:
            print("Transfer interrupted", name, type(exc).__name__, flush=True)
            if attempt == 4:
                raise SystemExit("Transfer incomplete") from None
            sleep(attempt + 1)
    key = check(part, item)
    os.link(part, final)
    part.unlink()
    return key


def main():
    os.umask(0o077)
    ROOT.mkdir(parents=True, mode=0o700, exist_ok=True)
    if ROOT.is_symlink() or ROOT.stat().st_mode & 0o077:
        raise ValueError("Not a private directory")
    for name in sorted(FILES, key=lambda s: FILES[s][0]):
        print(name, fetch(name), flush=True)
    print(json.dumps(dict(model=MODEL, revision=REVISION, bytes=TOTAL)))


if __name__ == "__main__":
    main()
