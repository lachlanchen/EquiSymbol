"""Decode actual desk downloads and verify them against the frozen reader trials."""

import gzip
import zipfile
import json
from pathlib import Path
from PIL import Image
from radial.stream_aliases import restore
from radial.stream_visible import Visible
from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio, Glyph
from research.stream_legend import sha, write
from research.stream_context_material import joint

PUBLIC = Path("evidence/stream-v1")
STUDIO = Path(".local/stream-v1/studio")
CONTEXT = STUDIO.parent / "contextual"
PIN = {
    "desk/model.json": "91abe75244f636ac4a00fb33b2d82d43582efc7c8e2e7c288cec99d8adbf7ddc",
    "impressions/ranks/result.json": "88a17573bfdba618971b823c3d653fc2774a20a61a23f434d60a5c9ff85e4b0c",
    "heritage/selective/confidence.json": "2f7544b06a06893c50b30437a87bd82ad2c2db68f4e241795a0791b19ea93286",
    "contextual/test-result.json": "b0c4449d3db1bd45da40aad329cdb019406d68e26c9b3e818651e18c170609b5",
}
TEST = "𒀭 𓁹 𡚾 水 ⽔ A Α А"


def check():
    if not __debug__ or any(sha(PUBLIC / p) != v for p, v in PIN.items()):
        raise ValueError("Wrong reader bindings")
    j, _ = joint()
    lens = Visible.load(j)
    files = {}

    def read(name):
        p = STUDIO / name
        files[name] = sha(p)
        return p.read_bytes()

    def payload(name, meta):
        raw = read(name + ".eqg")
        t = loads(raw, j)
        w = j.read(t)
        assert list(w.addresses) == meta["addresses"] and w.cells.fingerprint == meta["sha256"]
        assert [list(x) for x in w.objects] == meta["variable"]
        return w.cells, raw

    first, shown, last = json.loads(read("author.json"))
    original, raw = payload("author", first)
    pic, unmarked = payload("naked", shown)
    returned, saved = payload("resolved", last)
    tag = restore(lens, read("author.eqh"))
    assert tag.displayed.archive() == unmarked and dumps(tag.lexical) == saved == raw
    assert original.strip_labels() == returned.strip_labels() == tag.original.strip_labels()
    assert tag.displayed.visual.strip_labels() == pic.strip_labels()
    assert lens.inspect(original).reading.project() == TEST
    assert len(tag.displayed.projection.ambiguous) == 5 and first == last and tag.mixed
    assert lens.inspect(pic).reading.project().count("\ufffc") == 5
    read("desk-variants.png")
    conservative, initial = json.loads(read("sign-review.json"))
    original, _ = payload("uncoded", conservative)
    permissive, _ = payload("permissive", initial)
    with Image.open(STUDIO / "unknown.png") as img:
        assert original.strip_labels() == Folio((Glyph.from_image(img),)).strip_labels()
    read("unknown.png")
    (verdict,) = conservative["sign_policy"]
    assert not verdict["assigned"] and verdict["score"] < verdict["threshold"]
    assert "reading" not in conservative and "reading" in initial
    assert original.fingerprint != permissive.fingerprint
    checks = json.loads((PUBLIC / "contextual/test-result.json").read_bytes())
    assert all(sha(p) == v for p, v in checks["bindings"].items())
    choices = {}
    labels = json.loads((CONTEXT / "test-key.json").read_bytes())
    with zipfile.ZipFile(CONTEXT / "test.zip") as z, gzip.open(
        CONTEXT / "test-scores.jsonl.gz"
    ) as answers:
        for i, (label, line) in enumerate(zip(labels, answers, strict=True)):
            x = json.loads(line)["original"]
            a = x["decisions"]["full"] == label["head"]
            b = x["factors"]["chars"][0] == label["head"]
            for k, flag in {
                "first": i == 0,
                "gain": a and not b,
                "loss": b and not a,
                "wrong": not a,
                "last": i == len(labels) - 1,
            }.items():
                if not flag or k in choices:
                    continue
                original = read(f"context-{i}.png")
                assert original == z.read(f"{i}.png")
                frozen = Folio.read(original)
                row = json.loads(read(f"context-{i}.json"))
                info = row["trace"]
                assert info["chosen"] == x["decisions"]["full"] and info["factors"] == x["factors"]
                assert info["index"] == 24 and info["alternatives"][0][0] == info["chosen"]
                whole, _ = payload(f"context-{i}", row["input"])
                assert x["wire"] == whole.fingerprint == frozen.fingerprint
                assert frozen.strip_labels() == whole.strip_labels()
                choices[k] = {"ordinal": i, "right": a, "visual_right": b}
    assert len(choices) == 5
    return dict(
        bindings=PIN,
        code={
            p: sha(p)
            for p in (
                "radial/stream_desk.py",
                "radial/desk/desk.js",
                "radial/desk/index.html",
                "research/check_stream_desk_reading.py",
            )
        },
        spelling=dict(
            input=TEST,
            display_addresses=len(shown["addresses"]),
            ambiguous=5,
            bits=tag.bits,
            bytes=len(tag.rank),
            marked_file_bytes=filesize("author.eqh"),
            pure_file_bytes=len(unmarked),
            restored_bytes=len(saved),
        ),
        conservative=verdict,
        context=choices,
        files=files,
        scope="Replay of actual downloads. The image hashes authenticate the original inputs. Contextual estimates use the fixed 57,344 checkpoint. Per-case readings remain private.",
    )


def filesize(name):
    return (STUDIO / name).stat().st_size


if __name__ == "__main__":
    target = PUBLIC / "desk/reading.json"
    result = check()
    write(target, result)
    print(sha(target), result["context"], result["spelling"])
