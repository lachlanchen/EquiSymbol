"""Restore a released visual evidence adapter only for its registered parent."""
import json
from pathlib import Path

from research.chat_assets import checksum

ACTIVE = Path("models/vision-chat/page-evidence.json")
CONFIG = Path("models/vision-chat/controls/page-evidence.json")


def config_path(pin):
    filename=pin.get("config_file",CONFIG.name)
    if filename not in ("page-evidence.json","page-utility.json","paired-reading.json",CONFIG.name):
        raise ValueError("Unknown visual evidence model")
    return CONFIG.with_name(filename)


def configuration(weight):
    try:
        pin=json.loads(ACTIVE.read_text())
    except FileNotFoundError:
        return None
    if weight is None or pin["parent"]!=weight:
        return None
    if checksum(config_path(pin))!=pin["config"]:
        raise ValueError("The active evidence configuration changed")
    return pin["config"]


def from_configuration(device, source, path):
    if path.name == "paired-reading.json":
        from radial.vision_paired_reader import PairedReader
        return PairedReader(device, source, path)
    from radial.vision_evidence import EvidenceChat
    return EvidenceChat(device, source, path)


def restore(device,source,bundle):
    if bundle is None:
        from radial.vision_chat import VisionChat
        return VisionChat(device,source)
    pin=json.loads(ACTIVE.read_text())
    chat=from_configuration(device,source,config_path(pin))
    if chat.bundle!=bundle:
        raise ValueError("The evidence configuration changed during restore")
    return chat
