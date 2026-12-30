"""Serve one visual question reader. No companion, dictionary or page index."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import torch


ROOT = Path(__file__).resolve().parents[2]
GPU = "fb7f66775f0423197ae00b2eba62ae07ddbed83cc396342e279753cd76bcd359"
CHECK = "73e6a258eac5789f38d7cddd09841c3c800aab3b02f143ee2e1fc96ae94988d3"


def authenticated(directory=ROOT / "evidence" / "stream-v1" / "screen-energy"):
    def get(key, pin):
        data = (directory / (key + ".json")).read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError("Changed GPU reading evidence")
        return json.loads(data)

    checked = get("check", CHECK)
    result = get("result", checked["result"])
    closing = get("closure", result["closure"])
    run = get("lines", GPU)
    if not (
        checked["verified"]
        and checked["calls"] == 2880
        and closing["verified"]
        and closing["emissions"]["lines"] == GPU
        and closing["render"] == run["render"]
    ):
        raise ValueError("Incomplete camera evaluation")
    return run["model"]


class Description:
    writer = None

    def __init__(self, study, device, elapsed, peak):
        self.about = dict(
            writer=False,
            shelf=False,
            only="study",
            modes=["study"],
            device=device,
            network=study.language,
            release=study.release,
            loading_seconds=elapsed,
            restore_peak_allocated=peak,
        )


@contextmanager
def standalone(cpu, *, motion=False):
    from ..visual_dialogue.runtime import machine
    from .. import follow_page, quick_reading, turn_reader
    from .question_series import Native
    from .room import Workspace

    began = perf_counter()
    # Reserve the physical device before any CUDA work. Keep it until shutdown.
    with machine("cpu" if cpu else "0") as device:
        if motion:
            from .. import story_camera

            active = Native(story_camera.load(device), "motion")
            active.release = story_camera.CHECK
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
        elif cpu:
            active = Native.open("printed")
            active.release = follow_page.RELEASES["printed"]
            peak = None
        else:
            fitted = authenticated()
            if fitted["reader"] != follow_page.RELEASES["cited"]:
                raise ValueError("Unexpected learned reader")
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = False
            base = turn_reader.Reader.load(
                sha256=fitted["reader"],
                root=turn_reader.DEFAULT.parent / "marked-evidence" / "root",
                device=device,
                graphs=True,
            )
            # The line reader is unchanged. Resolve native cuts by their rectangles.
            proof = ROOT / "evidence" / "stream-v1" / "quick-reading" / "result.json"
            raw = proof.read_bytes()
            if (
                sha256(raw).hexdigest()
                != "57158d738a27abb46af3f2afa1cbee1ba2fef2adfa00bc1f255e4b4cac6681e2"
                or not json.loads(raw)["qualified"]
            ):
                raise ValueError("Missing indexed reader comparison")
            net = quick_reading.Reader.load(shared=base, device=device)
            if net.sensor.release != fitted["camera"] or net.base is not base:
                raise ValueError("Unexpected camera or reader")
            active = Native(net, "printed")
            active.release = GPU
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
        about = Description(
            active, "cpu" if cpu else "cuda:0", perf_counter() - began, peak
        )
        work = Workspace(about, study=active)
        try:
            yield work
        finally:
            work.clear()


def main(args, serve):
    if args.motion and args.check:
        from .. import story_camera

        story_camera.authenticated()
        print(
            json.dumps(
                dict(
                    network="motion", release=story_camera.CHECK, device="weights only"
                )
            )
        )
        return
    with standalone(args.cpu or args.check, motion=args.motion) as work:
        print(json.dumps(work.net.about, sort_keys=True), flush=True)
        if not args.check:
            serve(work, args.port)
