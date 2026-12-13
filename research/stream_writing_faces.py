"""Reproducible additional font inventory. Retain original OFL sources locally."""

from hashlib import sha1
import os
from pathlib import Path
import time
import requests
from research.stream_legend import write, sha, read
from research.emit_stream_inline import cpu, receipt

PUB = Path("evidence/stream-v1/handwriting/recognition/")
LOCAL = Path(".local/stream-v1/handwriting/recognition/")
ARCHIVE = Path(".local/stream-v1/materials/calligraphic")
ROOT = ARCHIVE.parent / "historical-faces"
FILES = PUB / "fonts.json"
PIN = "6efdb8e0dab65a96554bb689e1702f76460efdccb9c66c42faace6b23bdd02c5"
SOURCES = [
    [
        "jasonhandwriting/JasonHandwriting",
        "e488583c07077850aa4a2a6280baa20374cccde2",
        {
            "README.md": [1012, "9383b69e259f44281c0e62365573d08e3a29622b"],
            "JasonHandwriting1.ttf": [8921060, "da8ebc797131f8b1f528ab9d241041fcfbffd8b8"],
            "JasonHandwriting2.ttf": [5378712, "26e182d9e576e31e594273bdad9b92b26de4fdef"],
            "JasonHandwriting3.ttf": [6089404, "25e200de7ba271aae456fe7f30db356f84e85561"],
            "JasonHandwriting4.ttf": [4137276, "68f31a15b54491b8a7285b2265b036aa57f56484"],
            "JasonHandwriting5.ttf": [5923696, "3fbeb44c035191c590be6f1a5a05a6580369032d"],
            "JasonHandwriting6.ttf": [7462032, "51bfb51b3383c2969c45799c970245b97d634558"],
            "JasonHandwriting7.ttf": [9254640, "7852ae950a837601dcb7d66b7d3ceb0df42aaa24"],
            "JasonHandwriting8.ttf": [8030664, "c7f4a3ed73cc3a498d2a897108212be03e19e1c8"],
            "JasonHandwriting9.ttf": [8379644, "a8f0295b84d70748ce21284266f7d462f9a10425"],
        },
    ],
    [
        "Chenyu-otf/chenyuluoyan_thin",
        "6e36815b0bec9f4f948298698d00b27a5f0b65c1",
        {
            "license.txt": [4506, "23a40dbecdc3ce1c191d9efc9f2bef5dd8843346"],
            "ChenYuluoyan-2.0-Thin.ttf": [9522140, "647b14819d9a734eec5800bcbbff0f5cad2d42cf"],
        },
    ],
    [
        "ButTaiwan/iansui",
        "9d9a8e68bf1e138dd91e562eeff28d95bca33196",
        {
            "OFL.txt": [4387, "a0ac83f276c6f47cba5c09fd96bd599bc175e399"],
            "fonts/ttf/Iansui-Regular.ttf": [9447424, "3dcc17971252ea3c23f1eac4e6277e762f4566d0"],
        },
    ],
    [
        "lxgw/LxgwWenKai",
        "f4cc16fa07f7d115135d203065e711d43c3076d3",
        {
            "OFL.txt": [5171, "bb1634cb03ee7202d5c66bf2754705493bd73e1e"],
            "fonts/TTF/LXGWWenKai-Regular.ttf": [25928940, "7f8f031dc5c6c5ba1913d93c36d4667c1e311cea"],
        },
    ],
    [
        "lxgw/LxgwWenKaiTC",
        "dd9464779864a7d3efa7626498b9a39fa880097a",
        {
            "OFL.txt": [4395, "72694770c120925ea3d0940c2cbf635c85d1dae4"],
            "fonts/TTF/LXGWWenKaiTC-Regular.ttf": [15341148, "badae37821982559892cd32082e139b248f8490a"],
        },
    ],
]


def location(name, part):
    d = ROOT if name == "lxgw/LxgwWenKaiTC" else ARCHIVE / name.split("/")[0]
    return d / Path(part).name


def obtain(r, q, part, length, blob):
    url = f"https://raw.githubusercontent.com/{r}/{q}/{part}"
    target = location(r, part)
    fresh = not target.exists()
    if fresh:
        if target.parent == ROOT:
            raise FileNotFoundError("Reuse existing historical support")
        for attempt in range(3):
            try:
                with requests.get(url, stream=True, timeout=(15, 70)) as res:
                    res.raise_for_status()
                    content = res.raw.read(length + 1, decode_content=True)
                break
            except requests.exceptions.RequestException:
                if attempt == 2:
                    raise
    else:
        content = target.read_bytes()
    if len(content) != length or sha1(f"blob {length}\0".encode() + content).hexdigest() != blob:
        raise ValueError("Unexpected original address " + part)
    if not part.endswith(".ttf"):
        if b"sil open font license" not in content.lower():
            raise ValueError("Missing upstream OFL declaration " + r)
    elif content[:4] != b"\0\1\0\0":
        raise ValueError("Expected a TrueType sfnt")
    if fresh:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".incoming")
        tmp.write_bytes(content)
        tmp.chmod(0o444)
        os.replace(tmp, target)
    return dict(upstream=r, file=part, revision=q, url=url, sha256=sha(target), blob=blob, bytes=length)


def restore(pin):
    if sha(PUB / "material.md") != PIN or not pin or sha(FILES) != pin:
        raise ValueError("Unknown source release")
    lock = read(FILES)
    assert lock["rules"] == PIN and lock["program"] == sha(__file__) and len(lock["files"]) == 18
    for a in lock["files"]:
        path = location(a["upstream"], a["file"])
        if sha(path) != a["sha256"]:
            raise ValueError("Unexpected face")
    return [a for a in lock["files"] if a["file"].endswith(".ttf")]


def main():
    root = cpu()
    t = time.perf_counter()
    assert __debug__ and not FILES.exists() and sha(PUB / "material.md") == PIN
    total = sum(n for r, q, d in SOURCES for n, k in d.values())
    assert total < 260 * 2**20
    items = []
    for r, q, parts in SOURCES:
        for k, (size, dg) in parts.items():
            f = obtain(r, q, k, size, dg)
            print(r, k, size, round(time.perf_counter() - t, 1))
            items.append(f)
    assert len(items) == 18
    write(FILES, dict(program=sha(__file__), rules=PIN, bytes=total, files=items, cost=receipt(root, t)))
    assert len(restore(sha(FILES))) == 13
    print("fonts", sha(FILES))


if __name__ == "__main__":
    main()
