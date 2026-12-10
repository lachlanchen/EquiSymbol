"""Lease a free training GPU for one reply and release it when the child exits."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess


@contextmanager
def adapter_snapshot(path):
    try:
        handle = path.open("rb")
    except FileNotFoundError:
        yield None, None
        return
    with handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
        # An atomic promotion can replace the directory entry during a CPU read.
        # This descriptor still names the inode whose bytes we just hashed.
        yield digest, Path(f"/proc/self/fd/{handle.fileno()}")


def available_gpu(index):
    def query(*flags):
        return subprocess.run(["nvidia-smi", "-i", index, *flags, "--format=csv,noheader,nounits"],
                              check=True, capture_output=True, text=True, timeout=4).stdout.strip()
    try:
        uuid, memory = query("--query-gpu=uuid,memory.free").split(",")
        if not uuid.startswith("GPU-") or int(memory.strip()) < 8192:
            return None
        if query("--query-compute-apps=pid"):
            return None
        return uuid.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@contextmanager
def idle_gpu(index=None, lock_path=None):
    if index is None:
        index = os.environ.get("EQUISYMBOL_CHAT_GPU_INDEX")
    if not index:
        yield None
        return
    if lock_path is None:
        from research.vision_paths import ilm_root
        try:
            lock_path = ilm_root() / "artifacts/ilm_gpu0.lock"
        except FileNotFoundError:
            yield None
            return
    try:
        lease = lock_path.open("a")
    except OSError:
        yield None
        return
    with lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        yield available_gpu(index)
