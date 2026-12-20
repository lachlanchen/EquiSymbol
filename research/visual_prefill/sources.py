"""Fetch publisher originals at immutable revisions for first-time transfer."""

from pathlib import Path
import sys
import time

import pyarrow.parquet as pq
import requests

from research.visual_dialogue import common as c

C = Path("research/visual_prefill")
E = c.BASE / "visual-prefill"
W = c.HOME / "visual-prefill"
D = W / "external"
RULE = "64d1bd37fd6bacca049a776d0f018f99b7cf0ef8b5f20308d642fedad015a182"
SVAMP = "78e727689e1c1bebfc4be39c446898e8e10b0518"
CEVAL = "617524a00b307ff6f9933702f724131fe12ca7ce"
SUBJECTS = (
    "high_school_chinese high_school_geography high_school_history "
    "high_school_mathematics high_school_physics high_school_politics "
    "middle_school_geography middle_school_history middle_school_mathematics "
    "middle_school_physics middle_school_politics art_studies "
    "chinese_language_and_literature education_science modern_chinese_history "
    "sports_science teacher_qualification logic professional_tour_guide"
).split()
URLS = {
    "SVAMP.json": f"https://raw.githubusercontent.com/arkilpatel/SVAMP/{SVAMP}/SVAMP.json",
    **{
        f"{key}.parquet": f"https://huggingface.co/datasets/ceval/ceval-exam/resolve/{CEVAL}/{key}/val-00000-of-00001.parquet"
        for key in SUBJECTS
    },
}


def validate(file):
    if file.suffix == ".json":
        r = c.orjson.loads(file.read_bytes())
        assert len(r) == 1000 and all(
            {"ID", "Body", "Question", "Answer"}.issubset(x) for x in r
        )
        return len(r)
    src = pq.ParquetFile(file)
    need = set("ABCD") | {"question", "answer"}
    assert need.issubset(src.schema.names) and src.metadata.num_rows > 0
    return src.metadata.num_rows


def restore(pin):
    receipt = c.read(E / "publishers.json", pin)
    if set(receipt["files"]) != set(URLS):
        raise ValueError("Missing publisher files")
    for name, r in receipt["files"].items():
        assert r["url"] == URLS[name]
        assert validate(c.check(D / name, r["sha256"])) == r["rows"]
    return receipt


def fetch(pin):
    t = c.start()
    assert pin == RULE
    c.check(E / "protocol.md", pin)
    out = E / "publishers.json"
    if out.exists():
        raise FileExistsError(out)
    files = {}
    for name, u in URLS.items():
        file = D / name
        if not file.exists():
            for i in range(4):
                try:
                    res = requests.get(u, timeout=40)
                    if res.status_code != 200 or len(res.content) > 5_000_000:
                        raise OSError(res.status_code)
                    body = res.content
                    assert (
                        body.startswith(b"PAR1")
                        if file.suffix == ".parquet"
                        else len(c.orjson.loads(body)) == 1000
                    )
                    c.install(file, lambda f: f.write(body))
                    break
                except (OSError, AssertionError, ValueError):
                    if i == 3:
                        raise OSError(f"Cannot retrieve {name}") from None
                    time.sleep(2**i)
        files[name] = dict(
            url=u, sha256=c.sha(file), rows=validate(file), bytes=file.stat().st_size
        )
        print(name, files[name]["rows"], flush=True)
    print(
        "sources",
        c.save(
            out,
            dict(
                files=files,
                protocol=pin,
                source=c.sha(C / "sources.py"),
                cost=c.cost(t),
            ),
        ),
    )


if __name__ == "__main__":
    fetch(*sys.argv[1:])
