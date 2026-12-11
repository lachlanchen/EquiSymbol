"""Replay the original single-GPU update in an isolated directory using the installed material."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from research.chat_assets import checksum
from research.vision_paths import gpu_lock

ORIGIN=Path(__file__).resolve().parents[1]


def prepare(destination):
    dest=destination.resolve()
    if dest==ORIGIN:
        raise ValueError("Use a separate replay directory")
    receipt=dest/"replay-sources.json"
    sources=["radial","research","models/vision-chat/alphabet.json","models/vision-chat/alphabet.npz",
             "evidence/multimodal/assets.json","evidence/multimodal/data.json",
             ".local/multimodal/base",".local/multimodal/images",
             *[".local/multimodal/"+split+".jsonl" for split in ("train","validation","test")]]
    verified_storage = "evidence/multimodal/deterministic-storage/result.json"
    if (ORIGIN/verified_storage).is_file():
        sources.append(verified_storage)
    data=json.loads((ORIGIN/"evidence/multimodal/data.json").read_text())
    for split in ("train","validation","test"):
        if checksum(ORIGIN/".local/multimodal"/(split+".jsonl"))!=data[split]["sha256"]:
            raise ValueError("Source manifest differs from the published split")
    for name in sources:
        if not (ORIGIN/name).exists():
            raise FileNotFoundError(ORIGIN/name)
    signature={name:checksum(ORIGIN/name) for name in ("radial/vision_chat.py","research/train_vision_chat.py",
                "evidence/multimodal/assets.json","evidence/multimodal/data.json","models/vision-chat/alphabet.json")}
    if receipt.exists():
        if json.loads(receipt.read_text())!=signature:
            raise ValueError("Original inputs or implementation changed")
    elif dest.exists() and any(dest.iterdir()):
        raise ValueError("Choose an empty directory or resume an existing replay")
    dest.mkdir(exist_ok=True,parents=True)
    for name in sources:
        target=dest/name
        if not target.exists():
            target.parent.mkdir(exist_ok=True,parents=True)
            target.symlink_to(ORIGIN/name)
        elif target.resolve()!=(ORIGIN/name).resolve():
            raise ValueError("Replay source path changed")
    receipt.write_text(json.dumps(signature,indent=2)+"\n")
    return dest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    dest=prepare(args.directory)
    if args.prepare_only:
        print(dest)
        return
    with gpu_lock().open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        env=os.environ.copy()
        if not env.get("CUDA_VISIBLE_DEVICES"):
            env["CUDA_VISIBLE_DEVICES"]=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=uuid",
                "--format=csv,noheader"],text=True).strip()
        subprocess.run([sys.executable,"-u","-m","research.train_vision_chat"],cwd=dest,env=env,check=True)


if __name__=="__main__":
    main()
