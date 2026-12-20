"""The evaluated paired-page update. Use the same conversation and visual trunk."""

from . import runtime, sibling


WEIGHTS = "f8da9c8e00ec37354fe724a006724afdf82ac3239c658665815702f3fb724dd0"
BASE = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"


def load(device, *, expected=None):
    if expected is not None and expected != WEIGHTS:
        raise ValueError("The paired-page update differs from the requested update")
    path = runtime.MODELS.parent / "linked-pages" / "regular.safetensors"
    if not path.is_file():
        raise FileNotFoundError(
            "The paired-page update requires the local receipt and book fit. "
            "Choose --model public for the published reader."
        )
    return sibling.load(
        "linked-regular", path, expected=WEIGHTS, base=BASE, device=device
    )
