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
