"""Extract only the trained 16 px canvas and its separate optional interpreter."""

from hashlib import sha256
from safetensors import safe_open
from safetensors.numpy import save
from radial.stream_small_canvas import PARTS, FOLDER
from radial.stream_page_fill import receipt, RELEASE


def project():
    path, _ = receipt(RELEASE)
    files = {}
    with safe_open(str(path), framework="numpy", device="cpu") as h:
        for name, pin in PARTS.items():
            state = {k[len(name) + 1 :]: h.get_tensor(k) for k in h.keys() if k.startswith(name + ".")}
            raw = save(state)
            if sha256(raw).hexdigest() != pin:
                raise ValueError("Reencoded weights differ")
            files[FOLDER / (name + ".safetensors")] = raw
    FOLDER.mkdir(parents=True, exist_ok=True)
    for fn, content in files.items():
        if fn.exists():
            if fn.read_bytes() != content:
                raise FileExistsError(fn)
        else:
            with fn.open("xb") as f:
                f.write(content)
        print(fn.name, len(content), sha256(content).hexdigest())


if __name__ == "__main__":
    project()
