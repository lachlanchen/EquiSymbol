"""Optional whole-board energy counter; keep driver-specific libraries out of PyTorch."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from research.vision_paths import ilm_root


def snapshot():
    try:
        runner=shutil.which("with-current-nvidia")
        command=([runner] if runner else [])+[sys.executable,"-m","scripts.measure_writer_energy","--gpu","0"]
        p=subprocess.run(command,cwd=ilm_root(),timeout=10,check=True,capture_output=True,text=True)
        result=json.loads(p.stdout)
        # Only charge a counter belonging to the single explicitly selected device.
        if os.environ.get("CUDA_VISIBLE_DEVICES")!=result["uuid"]:
            return None
        return result
    except (OSError,ValueError,subprocess.SubprocessError):
        return None


def cumulative(previous,start):
    end=snapshot()
    if previous is None or not start or not end or start["uuid"]!=end["uuid"] or end["millijoules"]<start["millijoules"]:
        return None
    return previous+end["millijoules"]-start["millijoules"]
