"""Run the workstation launcher on a paragraph, photograph and recovered answer."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from hashlib import sha256
import json
import sys
import os


BASE = Path("evidence/stream-v1")
LOCAL = BASE / "studio-ink"
PORT = BASE / "studio-port"
LAUNCH = Path("tools/ilm-unified")
IMAGE = BASE / "pictured-reading/examples/columns.png"
GUIDE = Path("research/studio_port/commands.py")
POOL = [
    "--text",
    "The riverside pool opens on 18 June. The indoor pool will reopen on 30 July.",
    "--question",
    "When will the indoor pool reopen?",
]
TOUR = [
    "--file",
    str(IMAGE.resolve()),
    "--layout",
    "columns",
    "--question",
    "Where does the afternoon tour start?",
]
NORTH = [
    "--text",
    "The seal at the north gate is 𓁺. The seal at the south gate is 𒀸.",
    "--question",
    "What is the seal at the north gate?",
    "--temporary",
]
BACK = ["--file", "pool/answer/reading.eqr", "--mode", "read"]


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def main(pin):
    os.umask(0o077)
    ref = PORT / "check.json"
    lock = LOCAL / "trial.json"
    dest = LOCAL / "commands.json"
    assert checksum(ref) == pin and not dest.exists()
    current = json.loads(ref.read_text())
    owner = json.loads(lock.read_text())
    assert current["verified"] and current["trial"] == checksum(lock)
    for path, h in owner["bindings"].items():
        assert checksum(Path(path)) == h
    cases = current["service"]["calls"]
    pins = {str(p): checksum(p) for p in (ref, lock, GUIDE, IMAGE, LAUNCH)}
    rows = {}
    with TemporaryDirectory(dir=".local/stream-v1/studio-port") as here:
        for name, key, argv in [
            ("pool", "notice0", POOL),
            ("back", None, BACK),
            ("tour", "columns", TOUR),
            ("north", "drawn", NORTH),
        ]:
            t = perf_counter()
            with open(Path(here) / (name + ".json"), "wb") as f:
                sub = subprocess.run(
                    [LAUNCH.resolve(), *argv, "--out", name],
                    cwd=here,
                    stdout=f,
                    timeout=660,
                )
            assert sub.returncode == 0
            elapsed = perf_counter() - t
            rec = json.loads(Path(here, name + ".json").read_text())
            trace = rec["trace"]
            out = Path(here, name)
            assert json.loads((out / "trace.json").read_text()) == trace
            values = {}
            if key is None:
                assert trace["status"] == "shown"
                refsha = rows["pool"]["fields"]["answer"]
                assert (
                    checksum(out / "input/reading.eqr")
                    == refsha
                    == trace["input_sha256"]
                    == trace["reply_sha256"]
                )
                values["input"] = refsha
            else:
                expected = cases[key]
                assert expected["status"] == trace["status"]
                assert expected["steps"] == [
                    v["action"] for v in trace["writing"]["steps"]
                ]
                assert (
                    expected["bounds"] == trace["bounds"]
                    and expected["stop"] == trace["writing"]["stop"]
                )
                for n, k in (
                    ("input", "source"),
                    ("question", "question"),
                    ("answer", "reply"),
                    ("citation", "citation"),
                ):
                    path = out / n
                    if expected[k] is not None:
                        assert checksum(path / "reading.eqr") == expected[k]["sha"]
                        assert all(
                            (path / (p + ".png")).is_file()
                            for p in ("original", "reading")
                        )
                        values[n] = expected[k]["sha"]
                    else:
                        assert not path.exists()
            rows[name] = dict(
                seconds=elapsed,
                fields=values,
                text=rec["text"],
                status=trace["status"],
                bounds=trace.get("bounds"),
            )
            print(
                name, rows[name]["status"], round(elapsed, 2), len(values), flush=True
            )
    assert rows["pool"]["text"] == rows["back"]["text"]
    for file, h in pins.items():
        assert checksum(Path(file)) == h
    with dest.open("x", encoding="utf-8") as handle:
        json.dump(
            dict(stage="commands", verified=True, bindings=pins, requests=rows),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        handle.write("\n")
    print(checksum(dest))


if __name__ == "__main__":
    main(*sys.argv[1:])
