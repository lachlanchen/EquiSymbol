import fcntl
import json
from radial.vision_progress import snapshot


def test_progress_distinguishes_live_optimization_from_interrupted_run(tmp_path):
    manifest="a"*64
    (tmp_path/"owner.json").write_text(json.dumps(dict(manifest=manifest,state="training_or_evaluating")))
    folder=tmp_path/"rounds"/manifest
    folder.mkdir(parents=True)
    progress=folder/"progress.json"
    with (tmp_path/"owner.lock").open("w") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX)
        assert snapshot(tmp_path,tmp_path)["phase"]=="preparing_or_evaluating_original"
        progress.write_text(json.dumps(dict(rows=4,total=8,steps=1)))
        assert snapshot(tmp_path,tmp_path)["phase"]=="training"
        progress.write_text(json.dumps(dict(rows=8,total=8,steps=2)))
        assert snapshot(tmp_path,tmp_path)["phase"]=="evaluating_update"
    assert snapshot(tmp_path,tmp_path)["phase"]=="offline"


def test_status_follows_owner_of_the_exact_gpu_lease(tmp_path):
    import os
    from radial.vision_progress import study_process
    lease=tmp_path/"lease"
    lease.touch()
    st=lease.stat()
    address=f"{os.major(st.st_dev):x}:{os.minor(st.st_dev):x}:{st.st_ino}"
    (tmp_path/"locks").write_text(f"1: -> FLOCK ADVISORY WRITE 13 {address} 0 EOF\n1: FLOCK ADVISORY WRITE 12 {address} 0 EOF\n")
    (tmp_path/"12").mkdir()
    (tmp_path/"12/cmdline").write_bytes(b"python\0-u\0-m\0research.vision_transfer\0")
    assert study_process(lease,tmp_path)=="research.vision_transfer"
