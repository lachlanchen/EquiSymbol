"""Install only authenticated versions of the two small decision models."""

from equisymbol.studio_ink import assets
from .choice import Weight

ROOT = assets.HERE / "mixed-quotes"
SCRIPT = None
CHOICE = None
RECOMMENDED = False


def weights():
    if not SCRIPT or not CHOICE:
        raise ValueError("The paragraph reader needs two verified weights")
    return Weight.load(ROOT / "script.npz", SCRIPT), Weight.load(
        ROOT / "change.npz", CHOICE
    )
