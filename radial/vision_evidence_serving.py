"""Restore a released visual evidence adapter only for its registered parent."""
import json
from pathlib import Path

from research.chat_assets import checksum

ACTIVE = Path("models/vision-chat/page-evidence.json")
CONFIG = Path("models/vision-chat/controls/page-evidence.json")


def configuration(weight):
    try:
        pin=json.loads(ACTIVE.read_text())
    except FileNotFoundError:
        return None
    if weight is None or pin["parent"]!=weight:
        return None
    if checksum(CONFIG)!=pin["config"]:
        raise ValueError("The active evidence configuration changed")
    return pin["config"]


def restore(device,source,bundle):
    if bundle is None:
        from radial.vision_chat import VisionChat
        return VisionChat(device,source)
    from radial.vision_evidence import EvidenceChat
    chat=EvidenceChat(device,source,CONFIG)
    if chat.bundle!=bundle:
        raise ValueError("The evidence configuration changed during restore")
    return chat
