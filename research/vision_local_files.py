"""Check that local training assets exist independently of published score receipts."""
import json
from pathlib import Path
from research.chat_assets import checksum


def local_splits_ready(work, receipt):
    if not receipt.is_file():
        return False
    data=json.loads(receipt.read_text())
    for split in ("train","validation","test"):
        path=work/(split+".jsonl")
        if not path.is_file():
            return False
        if checksum(path)!=data[split]["sha256"]:
            raise ValueError(f"Local {split} manifest differs from the published preparation")
    return True


def verify_assets(work, receipt):
    if not receipt.is_file():
        return False
    return all(verify_category(work,key,entry) for key,entry in json.loads(receipt.read_text()).items())


def verify_category(work, category, source):
    for record in source["files"]:
        path=work/category/Path(record["file"]).name
        if not path.is_file():
            return False
        if path.stat().st_size!=record["bytes"] or checksum(path)!=record["sha256"]:
            raise ValueError(f"Local {category} asset differs from the pinned release: {path.name}")
    return True
