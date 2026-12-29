"""A local, research-only update for Chinese screenshot questions."""

from types import SimpleNamespace
from . import library

ROOT = library.ROOT / ".local/stream-v1/mark-transfer"
MANIFEST = "deefb15f3911dd714348659365c394a9f3df90e0211cd61ea91d90842b96b512"
DELIVERY = "5cb36f206fc9d584fe8be336e1757776ff5d291ba22e55ea31fa501ae78a5e7f"


def checked(reader):
    from . import specialist, pages
    import json

    receipt = (
        library.ROOT / "evidence/stream-v1/mark-transfer/delivery.json"
    ).read_bytes()
    if pages.sha(receipt) != DELIVERY:
        raise ValueError("Changed screenshot release")
    info = json.loads(receipt)
    if (
        not info["enabled"]
        or info["manifest"] != MANIFEST
        or not info["details"]["passed"]
    ):
        raise ValueError("The screenshot update did not pass the application check")
    spec, _ = specialist.package(ROOT, MANIFEST, SimpleNamespace(stamp=reader))
    if spec["selected"] != info["selected"]:
        raise ValueError("Wrong screenshot update")
    return spec


def attach(model):
    from . import specialist

    checked(model.eye.stamp)
    return specialist.Session.attach(model, ROOT, MANIFEST)
