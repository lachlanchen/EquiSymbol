"""Run only the serving tree in an empty user profile without outside access.

The directory at /model contains the linked standalone installation. The
caller must hold the project GPU lock for tests with the writing body.
"""

from pathlib import Path
import os
import shutil
import site
import sys
import subprocess

from tools import glyph_port as kit

HERE = kit.ROOT / ".local/stream-v1/studio-port"
ROOT = HERE / "edition"
HOME = "/home/reader"


def isolated(root, out, *, gpu=False, program=None, wrappers=()):
    """Return an argv list. Paths under the study checkout are never mounted wholesale."""
    q, _ = kit.manifest(root)
    args = [
        shutil.which("bwrap"),
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-net",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        HOME,
    ]

    def ro(src, dst=None):
        if not Path(src).exists():
            raise FileNotFoundError(src)
        args.extend(("--ro-bind", str(src), str(src if dst is None else dst)))

    ro("/usr")
    ro("/sys")
    for name in ("bin", "lib", "lib64", "sbin"):
        args.extend(("--symlink", "usr/" + name, "/" + name))
    for n in ("ld.so.cache", "localtime", "fonts"):
        ro("/etc/" + n)
    ro(sys.prefix)
    private = Path(site.getusersitepackages())
    if private.is_dir():
        ro(private, HOME + "/" + str(private.relative_to(Path.home())))
    node = Path(shutil.which("node")).resolve()
    if (
        int(
            subprocess.check_output([node, "--version"], text=True)
            .split(".")[0]
            .lstrip("v")
        )
        < 22
    ):
        raise RuntimeError("Glyph Studio requires Node.js 22 or later on PATH")
    ro(node, "/opt/runtime/bin/node")
    ro(root, "/model")
    if program is not None:
        ro(program, "/trial.py")
    args.extend(("--bind", str(out), "/output", "--chdir", "/output"))
    env = dict(
        PATH="/opt/runtime/bin:/usr/local/bin:/usr/bin:/bin",
        HOME=HOME,
        LANG="C.UTF-8",
        TZ="UTC",
        USER="reader",
        LOGNAME="reader",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="0" if gpu else "-1",
        CUDA_CACHE_DISABLE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    # Expose the six named input files only. Do not bind a user cache or
    # any other model, browser, project or training directory.
    if gpu:
        args.extend(("--tmpfs", "/model/.local/multimodal"))
        cache = kit.HUB / q["revision"]
        dst = Path(HOME) / cache.relative_to(Path.home())
        for n in q["base"]:
            ro((cache / n).resolve(), dst / n)
        for name in ("nvidia0", "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"):
            dev = "/dev/" + name
            args.extend(("--dev-bind", dev, dev))
        for path in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
            if path and (Path(path) / "libcuda.so.1").is_file():
                ro(path, "/opt/driver")
                env["LD_LIBRARY_PATH"] = "/opt/driver"
                break
    for i, x in enumerate(wrappers):
        ro(x, "/sample/" + str(i))
    for k, v in env.items():
        args.extend(("--setenv", k, v))
    return args + ["--", sys.executable, "-Bu"]


def run(prog, out, *, root=ROOT, timeout=90, **kw):
    result = subprocess.run(
        isolated(root, out, **kw) + prog,
        timeout=timeout,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        print(result.stderr[-2500:], file=sys.stderr)
        raise RuntimeError(f"Standalone program exited with {result.returncode}")
    return result.stdout


def smoke():
    from tempfile import TemporaryDirectory

    code = """
from pathlib import Path
import sys,os
sys.path.insert(0,'/model')
from equisymbol.studio_ink import cli,desk,server
from research.vision_paths import gpu_lock
assert os.listdir('/home/reader')==['.local'] or not os.listdir('/home/reader')
with desk.session(False) as g:
    for opt in ('rows','columns','strokes','letters'):
        print(opt,flush=True,file=sys.stderr)
        r=g.submit(server.EXAMPLE,'read',layout=opt)
        assert r.source.eqr and r.source.eqr==r.reply.eqr
        print(opt,r.source.record['count'],r.report['reader'])
    for txt in ['早上好。', 'Hà Nội', '𒀸𓁺']:
        assert g.submit(txt,'read').source.eqr
"""
    with TemporaryDirectory(dir=HERE) as d:
        print(run(["-c", code], d, timeout=280))


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        smoke()
    else:
        raise ValueError("Expected smoke")
