"""Verify which native weights changed, the completed step count and the actual browser decoder."""
from pathlib import Path

from safetensors import safe_open
import torch

from research.native_glyph_data import put, read, sha
from research.train_native_grounded import BATCH, PARENT, PIN, PUBLIC, WORK, reading_schedule
from research.verify_native_browser import compare


def audit():
    torch.set_num_threads(1)
    prior = PARENT/"model.safetensors"
    candidate = WORK/"terminal/model.safetensors"
    receipt = read(WORK/"terminal/release.json")
    fit = read(WORK/"fit.json")
    counts = read(Path("evidence/native-glyph-v1/source-copy/data.json"))["train"]
    plan = reading_schedule(counts["en"])
    if sha(prior)!=PIN or sha(candidate)!=fit["weights"] or fit["weights"]!=receipt["weights"]:
        raise ValueError("Frozen weights differ")
    if receipt["parent"]!=PIN or fit["parent"]!=PIN:
        raise ValueError("Predecessor differs")
    if (fit["step"]!=2*len(plan) or fit["exposures"]["reading_en"]!=2*counts["en"]
            or fit["exposures"]["reading_zh"]!=sum(lang=="zh" for lang,_ in plan)*BATCH):
        raise ValueError("Reading exposure differs from the registered schedule")
    previous = read(PARENT/"release.json")
    if (receipt["step"]!=previous["step"]+fit["step"]
            or receipt["targets"]!=previous["targets"]+fit["targets"]):
        raise ValueError("Cumulative update or token count differs")
    changed = {}
    frozen = []
    with safe_open(prior, "pt", device="cpu") as a, safe_open(candidate, "pt", device="cpu") as b:
        if a.keys()!=b.keys():
            raise ValueError("Exported topology differs")
        for key in a.keys():
            before, after = a.get_tensor(key), b.get_tensor(key)
            if before.shape!=after.shape or before.dtype!=after.dtype:
                raise ValueError(f"Exported tensor layout differs for {key}")
            trainable = any(key.startswith(f"layers.{i}.") for i in range(4,8))
            different = int(torch.count_nonzero(before!=after))
            if trainable:
                if not torch.isfinite(after).all() or different==0:
                    raise ValueError(f"Updated tensor {key} has no finite verified change")
                changed[key] = dict(elements=after.numel(), changed=different)
            elif different:
                raise ValueError(f"Frozen tensor changed in {key}")
            else:
                frozen.append(key)
    size = sum(t["elements"] for t in changed.values())
    if size!=fit["trainable"] or fit["parameters"]!=21_053_056:
        raise ValueError("Exported trainable count differs")
    browser = PUBLIC/"browser/parity.json"
    compare(WORK/"terminal", browser)
    put(PUBLIC/"audit.json",dict(weights=receipt["weights"],parent=PIN,fit=sha(WORK/"fit.json"),
        cumulative_step=receipt["step"], cumulative_targets=receipt["targets"],
        trainable=size, parameters=fit["parameters"], frozen=frozen, changed=changed,
        browser=sha(browser), actual_browser_outputs=len(read(browser)["cases"])))
    put(PUBLIC/"fit.json",fit)
    print("Verified",len(changed),"updated tensors and",len(frozen),"unchanged tensors.",flush=True)


if __name__=="__main__":
    audit()
