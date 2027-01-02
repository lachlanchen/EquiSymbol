"""Install only authenticated versions of the two small decision models."""

from equisymbol.studio_ink import assets
from .choice import Weight

ROOT = assets.HERE / "mixed-quotes"
SCRIPT = "2075750997405b9349f5bce2ea5f484fe57b76dd4b8503b8903ff48a245d6bfa"
CHOICE = "b4233c7c6aea02ff5e206e5ed351dfe159485ba7b8b94a10d4bef7b6d1dd8c9f"
RECOMMENDED = False


def weights():
    if not SCRIPT or not CHOICE:
        raise ValueError("The paragraph reader needs two verified weights")
    return Weight.load(ROOT / "script.npz", SCRIPT), Weight.load(
        ROOT / "change.npz", CHOICE
    )
