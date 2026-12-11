"""Train the last four native decoder blocks on complete article answers and matched rehearsal."""
from collections import Counter
import fcntl
import hashlib
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from radial.native_chat import restore
from research.native_glyph_data import PAIRS as PICTURED, TEXT, Sources, put, read, sha
from research.native_copy_data import WORK as READING
from research.train_native_copy import Packed
from research.train_native_dialogue import Conversations
from research.train_native_parallel import Pairs
from research.vision_paths import gpu_lock

PUBLIC = Path("evidence/native-grounded-v1")
RUN = Path(".local/native-glyph-v1")
WORK = RUN / "grounded"
PARENT = RUN / "balanced/terminal"
PIN = "f7ce6494cd6907b65d86ef8ccd2a96dde48bfa470550133f3e5bb4dbbda9d341"
SEED = 612131
BATCH = 32
stop_requested = False


def reading_schedule(n):
    """Each English row occurs once per independent shuffle. Keep both partial batches."""
    rng = np.random.default_rng(SEED)
    batches = []
    for _ in range(2):
        permutation = rng.permutation(n)
        batches.extend(permutation[i:i+BATCH] for i in range(0, n, BATCH))
    plan = []
    for i, indices in enumerate(batches):
        plan.append(("en", indices))
        if (i+1) % 2 == 0:
            plan.append(("zh", None))
    return plan


def source_bindings():
    paths = [PUBLIC/"protocol.md", Path(__file__), Path("radial/native_glyph.py"),
             Path("radial/block.py"), Path("research/train_native_dialogue.py"),
             Path("research/native_glyph_data.py"), Path("research/train_native_parallel.py"),
             Path("models/native-glyph/tokenizer.json"), PARENT/"release.json"]
    for meta, directory, names in [
        (Path("evidence/native-glyph-v1/source-copy/data.json"), READING, ("train.u16", "train.json")),
        (Path("evidence/native-glyph-v1/dialogue-data.json"), RUN/"dialogue", ("train.u16", "train.json")),
        (Path("evidence/native-parallel-v1/data.json"), RUN/"parallel", ("pairs.u16", "index.npy"))
    ]:
        saved = read(meta)["files"]
        if any(sha(directory/name) != saved[name] for name in names):
            raise ValueError(f"Training inputs differ from {meta}")
        paths.append(meta)
    base = Path("evidence/native-glyph-v1/sources.json")
    from research.native_glyph_data import DB
    if sha(DB) != read(base)["database"]:
        raise ValueError("Base image and text source changed")
    text_manifest = TEXT / "manifest.json"
    array = np.load(TEXT/"train_tokens.npy", mmap_mode="r")
    if hashlib.sha256(memoryview(array)).hexdigest() != read(text_manifest)["sha256"]["train_tokens"]:
        raise ValueError("Pretraining array differs")
    if sha(PICTURED/"train.json") != read(base)["pairs"]:
        raise ValueError("Pictured supervision differs")
    paths.extend((base, text_manifest, PICTURED/"train.json"))
    return {str(p): sha(p) for p in paths}


def indexed_answers(words, rows):
    width = max(p+n-1 for _,p,n,*_ in rows)
    x = torch.zeros((len(rows), width),dtype=torch.long)
    y = torch.full_like(x,-100)
    for i,(offset,p,n,*_) in enumerate(rows):
        s = torch.from_numpy(words[offset:offset+p+n].astype(np.int64))
        x[i,:p+n-1] = s[:-1]
        y[i,p-1:p+n-1] = s[p:]
    return x,y,None


def answer_loss(model, hidden, labels, per_question):
    keep = labels >= 0
    h, target = hidden[keep], labels[keep]
    group, slot = target // 64, target % 64
    costs = (F.cross_entropy(model.root(h).float(), group, reduction="none") +
             F.cross_entropy(model.conditional(h, group).float(), slot, reduction="none"))
    if per_question:
        nll = (costs / keep.sum(dim=1)[:, None].expand_as(labels)[keep]).sum() / len(labels)
    else:
        nll = costs.mean()
    actual = model.alphabet[target[::4]].float()/255
    valid = actual.sum(dim=-1)>0
    distance = F.binary_cross_entropy_with_logits(model.ink_head(h[::4]).float(),actual,reduction="none").mean(-1)
    return nll+.12*(distance*valid).sum()/valid.sum().clamp(min=1)


def rehearsal(j, rng, human, pairs, original):
    cycle, kind = divmod(j, 4)
    if kind == 0:
        name = sorted(human.domains)[cycle%len(human.domains)]
        pool = human.domains[name]
        return name, human.tensors([pool[i] for i in rng.integers(len(pool), size=16)])
    if kind == 1:
        lang = ("en","zh")[cycle%2]
        batch,_ = pairs.batch(lang, int(rng.integers(pairs.batches)))
        return "translation_"+lang, batch
    if kind == 2:
        return "pretraining", original.lm((68001+cycle)*10+1)
    # Every fifth visual rehearsal uses numeric ink; the rest cycle the four image tasks.
    slot = 10 if cycle%5==4 else 8
    batch, name = original.batch((90000+cycle-cycle//5)*10+slot)
    return name, batch


def fit():
    WORK.mkdir(parents=True, exist_ok=True)
    prep = source_bindings()
    if sha(PARENT/"model.safetensors") != PIN:
        raise ValueError("Released starting checkpoint differs")
    terminal = WORK/"terminal"
    if (WORK/"fit.json").exists():
        saved = read(WORK/"fit.json")
        if saved["bindings"]!=prep or sha(terminal/"model.safetensors") != saved["weights"]:
            raise ValueError("Completed grounded fit differs")
        return
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    model,tok,parent = restore(PARENT)
    teacher,_,_ = restore(PARENT)
    teacher.requires_grad_(False).eval().cuda()
    model.requires_grad_(False).train().cuda()
    for block in list(model.layers)[-4:]:
        block.requires_grad_(True)
    adapted = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(adapted, lr=.00009, fused=True, betas=(.9,.95), weight_decay=.04)
    reader = Packed(READING)

    human = Conversations("train")
    pairs = Pairs()
    original = Sources(tok)
    plan = reading_schedule(len(reader.domains["en"]))
    steps = 2*len(plan)
    step = targets = 0
    prior_seconds = 0.
    exposure = Counter()
    optfile = WORK/"optimizer.pt"
    if optfile.exists():
        state = torch.load(optfile, weights_only=True, map_location="cpu")
        if state["bindings"]!=prep or state["parent"]!=PIN:
            raise ValueError("Resume bindings differ")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step, targets, prior_seconds = state["step"], state["targets"], state["seconds"]
        exposure.update(state["exposures"])
        del state
    start = time.monotonic()
    def elapsed():
        return prior_seconds + time.monotonic()-start

    def save():
        tmp = WORK/"optimizer.partial"
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,targets=targets,
                        exposures=dict(exposure),seconds=elapsed(),bindings=prep,parent=PIN),tmp)
        tmp.replace(optfile)

    trainable = sum(t.numel() for t in adapted)
    put(WORK/"owner.json",dict(pid=os.getpid(),steps=steps,parent=PIN,device=os.environ["CUDA_VISIBLE_DEVICES"],
                               trainable=trainable,bindings=prep))
    while step < steps and not stop_requested:
        j, anchor = divmod(step,2)
        rng = np.random.default_rng(SEED+step+1)
        if anchor:
            domain,batch = rehearsal(j,rng,human,pairs,original)
        else:
            lang, picks = plan[j]
            pool = reader.domains[lang]
            if picks is None:
                picks = rng.integers(len(pool),size=BATCH)
            # The authenticated reading and dialogue arrays have identical offset/prefix/target layouts.
            batch = indexed_answers(reader.words, [pool[int(i)] for i in picks])
            domain = "reading_"+lang
        x,y,picture = batch
        x,y = x.cuda(),y.cuda()
        if picture is not None:
            picture = picture.cuda()
        lr = .00009*min(1,(step+1)/200)*(.1+.9*(1+math.cos(math.pi*(step+1)/steps))/2)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            hidden = model.hidden(x,picture)
            loss = answer_loss(model,hidden,y,per_question=not anchor)
            if anchor:
                positions = (y>=0).nonzero()
                offsets = np.sort(rng.choice(len(positions),min(64,len(positions)),replace=False))
                row,col = positions[torch.as_tensor(offsets,device=x.device)].T
                pred = model.distribution(hidden[row,col])
                with torch.no_grad():
                    fixed = teacher.distribution(teacher.hidden(x,picture)[row,col])
                divergence = F.kl_div(pred,fixed,reduction="batchmean",log_target=True)
                loss = .25*loss+.75*divergence
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(adapted,1.,error_if_nonfinite=True)
        opt.step()
        step+=1
        targets+=int((y>=0).sum())
        exposure[domain]+=len(y)
        if step%100==0 or step==steps:
            put(WORK/"progress.json",dict(step=step,steps=steps,domain=domain,targets=targets,
                loss=float(loss.detach()),grad=float(grad),seconds=elapsed(),exposures=dict(exposure)))
        if step%1000==0:
            save()
        if elapsed()>3600:
            save()
            raise RuntimeError("Reached the registered one-hour GPU limit")
    save()
    if step!=steps:
        return
    if exposure["reading_en"]!=2*len(reader.domains["en"]):
        raise RuntimeError("English epoch coverage differs")
    terminal.mkdir(exist_ok=True)
    weights = {k:v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype).contiguous()
               for k,v in model.state_dict().items()}
    cumulative = parent["step"]+step
    tmp = terminal/"model.partial"
    save_file(weights,str(tmp),metadata=dict(model="EquiSymbol Native Glyph LM",initialization="random",step=str(cumulative)))
    tmp.replace(terminal/"model.safetensors")
    digest = sha(terminal/"model.safetensors")
    put(terminal/"release.json",dict(step=cumulative,targets=parent["targets"]+targets,weights=digest,
                                     stage="grounded",parent=PIN))
    put(WORK/"fit.json",dict(step=step,targets=targets,exposures=dict(exposure),weights=digest,parent=PIN,
        bindings=prep,trainable=trainable,parameters=sum(p.numel() for p in model.parameters()),seconds=elapsed(),
        device=torch.cuda.get_device_name(),peak_cuda_bytes=torch.cuda.max_memory_allocated(),cumulative_step=cumulative))
    print("Exported",digest,"after",step,"steps",flush=True)


def stop(*_):
    global stop_requested
    stop_requested=True


if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    index = int(os.environ["EQUISYMBOL_TRAIN_GPU"])
    with gpu_lock().with_name(f"ilm_gpu{index}.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit()
