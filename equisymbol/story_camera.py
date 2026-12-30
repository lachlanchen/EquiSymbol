"""Two original images and a retained visual history for an English conversation."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = "bc74a5da23003be167c9c440a04347649b9e042f8e950d41a7d0f3f507b8afe7"
PROOF = ROOT / "evidence/stream-v1/photographed-turns"


def manifest(directory=PROOF, check=CHECK):
    """Authenticate the agreement test before offering the combined camera."""

    def read(name, expected):
        data = (directory / (name + ".json")).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("Different conversation evidence at " + name)
        return json.loads(data)

    end = read("check", check)
    result = read("result", end["result"])
    seal = read("seal", result["seal"])
    native = read("read", seal["read"])
    sources = read("sources", native["source"])
    decision = result["decision"]
    requirements = {"coverage", "archive", "superiority", "displaced_control"}
    if not (
        end["verified"]
        and end["requests"] == 12000
        and end["intervals"] == 96
        and end["application"]
        and decision["application"]
        and set(decision["required"]) == requirements
        and all(decision["required"].values())
        and seal["verified"]
        and seal["source"] == result["source"] == native["source"]
        and result["read"] == seal["read"]
        and sources["stats"]["remaining"]["later"] == 1200
        and seal["stats"]["lines"]["pages"] == 500
        and native["parameters"] == 1983104
        and end["line"] == native["line_weights"]
        and end["reader"] == native["reader"]
    ):
        raise ValueError("The English conversation camera was not qualified")
    return native


def authenticated():
    from . import paper_search, turn_reader

    data = manifest()
    turn_reader.checked(paper_search.ENGINE, data["line_weights"])
    raw = turn_reader.checked(
        turn_reader.DEFAULT / turn_reader.MANIFEST, data["reader"]
    )
    reader = json.loads(raw)
    if (
        reader["arm"] != "motion"
        or reader["weights"] != data["weights"]
        or paper_search.LINE != data["line_weights"]
    ):
        raise ValueError("The local readers differ from the conversation models")
    return data


def load(device="cuda:0"):
    """Restore in a process with sole use of its selected CUDA device."""
    import torch

    if torch.device(device).type != "cuda":
        raise ValueError("Use the English CPU reader when running without CUDA")
    from . import turn_reader, stream_camera

    manifest = authenticated()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    body = turn_reader.Reader.load(
        sha256=manifest["reader"], device=device, graphs=True
    )
    sensor = stream_camera.camera(device)
    if sensor.release != manifest["line_weights"] or body.mode != "motion":
        raise ValueError("Unexpected visual conversation model")
    return stream_camera.Reader(body, sensor)
