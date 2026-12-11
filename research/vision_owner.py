"""One persistent trainer; release CUDA and the shared GPU lock between rounds."""

import argparse
import fcntl
import json
import os
from pathlib import Path
from research.vision_paths import gpu_lock
import subprocess
import sys
import time

from research.vision_data import WORK, atom, digest
from research.vision_local_files import local_splits_ready, verify_assets

PROJECT_LOCK = gpu_lock()


def launch(manifest):
    key = digest(manifest.read_bytes())
    result = Path("evidence/multimodal/rounds")/key/"result.json"
    if result.exists():
        return
    with PROJECT_LOCK.open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        subprocess.run([sys.executable,"-u","-m","research.train_vision_chat","--manifest",str(manifest)],check=True)


def run():
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/"owner.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=WORK/"owner.json"
        assets=Path("evidence/multimodal/assets.json")
        data=Path("evidence/multimodal/data.json")
        if not verify_assets(WORK,assets):
            atom(state,dict(state="waiting_for_verified_downloads",pid=os.getpid()))
            subprocess.run([sys.executable,"-u","-m","research.multimodal_assets"],check=True)
            if not verify_assets(WORK,assets):
                raise RuntimeError("Incomplete local vision assets")
        if not local_splits_ready(WORK,data):
            atom(state,dict(state="preparing_sources",pid=os.getpid()))
            from research.vision_text_assets import acquire_text
            acquire_text()
            subprocess.run([sys.executable,"-u","-m","research.vision_data"],check=True)
            if not local_splits_ready(WORK,data):
                raise RuntimeError("Incomplete local training splits")
        while True:
            manifests=[WORK/"train.jsonl",*sorted((WORK/"queue").glob("*.jsonl"),key=lambda p:(p.stat().st_mtime_ns,p.name))]
            for manifest in manifests:
                key=digest(manifest.read_bytes())
                if (Path("evidence/multimodal/rounds")/key/"result.json").exists():
                    continue
                atom(state,dict(state="training_or_evaluating",manifest=key,pid=os.getpid()))
                launch(manifest)
            atom(state,dict(state="waiting_for_new_material",pid=os.getpid()))
            time.sleep(45)

if __name__=="__main__":
    run()
