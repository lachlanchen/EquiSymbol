"""Continue the native model on local JSONL text, conversations, and photographs."""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
from pathlib import Path
import signal
import tempfile

from safetensors.torch import save_file
import torch

from radial.native_chat import restore
from radial.native_corpus import Corpus, file_sha, require_disjoint
from radial.native_glyph import ASSETS


def save_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def save_training(run, model, optimizer, binding, step, targets):
    tmp = run / "optimizer.next"
    torch.save(dict(binding=binding, step=step, targets=targets,
                    model=model.state_dict(), optimizer=optimizer.state_dict()), tmp)
    tmp.replace(run / "optimizer.pt")


def export(run, model, parent, step, targets, validation, device):
    checkpoint = run / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    current = parent["step"] + step
    state = {k:v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype).contiguous()
             for k,v in model.state_dict().items()}
    model.load_state_dict(state, strict=True)
    scores = validation_loss(model, validation, device)
    tmp = checkpoint / "model.tmp"
    save_file(state, str(tmp), metadata={"step":str(current), "model":"EquiSymbol Native Glyph LM",
                                         "initialization":"random"})
    weights = checkpoint / "model.safetensors"
    tmp.replace(weights)
    save_json(checkpoint / "release.json", dict(weights=file_sha(weights), step=current,
              parent=parent["weights"], targets=parent["targets"]+targets,
              local_steps=step, local_target_tokens=targets, validation=scores,
              source_copy_rank=getattr(getattr(model,"copy_head",None),"rank",None)))
    return scores


def to_device(batch, device):
    x, y, pixels = batch
    return x.to(device), y.to(device), pixels.to(device) if pixels is not None else None


@torch.inference_mode()
def validation_loss(model, corpus, device, limit=64):
    """Token-weighted loss on fixed validation windows from both input modalities."""
    model.eval()
    ranks = sorted(range(len(corpus.rows)), key=lambda i: hashlib.sha256(f"native-validation/{i}".encode()).digest())
    nats, tokens = 0., 0
    for i in ranks[:limit]:
        x, y, image = to_device(corpus.batch([i]), device)
        nll, _ = model.loss(x, y, image)
        count = int((y >= 0).sum())
        nats += float(nll) * count
        tokens += count
    return dict(nats_per_token=nats/tokens, tokens=tokens, windows=min(limit,len(ranks)))


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.initial.resolve() in (output, output/"checkpoint"):
        raise ValueError("The source checkpoint and output run must differ")
    if args.updates<1 or args.batch<1 or not 2<=args.width<=512 or args.lr<=0 or args.save_every<1:
        raise ValueError("Use positive training settings and a window of 2–512 tokens")
    lock = (output/"training.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    halted = False
    def stop(*_):
        nonlocal halted
        halted = True
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,stop)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model, tokenizer, parent = restore(args.initial)
    model.to(device)
    with tempfile.TemporaryDirectory(dir=output, prefix="corpus-") as cache:
        corpora = []
        for split, file in (("train", args.train), ("validation",args.validation)):
            directory=Path(cache)/split
            directory.mkdir()
            corpora.append(Corpus(file,directory,tokenizer,args.width))
        train, val = corpora
        require_disjoint(train,val)
        binding = dict(train=train.binding,validation=val.binding,parent=parent["weights"],seed=args.seed,
                       width=args.width,batch=args.batch,lr=args.lr,tokenizer=file_sha(ASSETS/"tokenizer.json"))
        manifest = output / "training-inputs.json"
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != binding:
                raise ValueError("Training source or settings differ from this run")
        elif any((output/name).exists() for name in ("optimizer.pt","checkpoint","initial-validation.json")):
            raise ValueError("Existing training artifacts have no input manifest")
        else:
            save_json(manifest,binding)
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.95),weight_decay=.05)
        step, targets=0,0
        if (output/"optimizer.pt").exists():
            obj=torch.load(output/"optimizer.pt",map_location="cpu",weights_only=True)
            if obj["binding"]!=binding:
                raise ValueError("Input data, initialization or training settings differ from the saved run")
            model.load_state_dict(obj["model"],strict=True)
            optimizer.load_state_dict(obj["optimizer"])
            step,targets=obj["step"],obj["targets"]
            del obj
        if args.updates<step:
            raise ValueError("Requested total updates are below the restored step")
        if not (output/"initial-validation.json").exists():
            save_json(output/"initial-validation.json",validation_loss(model,val,device))
        model.train()
        use_bf16=device.type=="cuda" and torch.cuda.is_bf16_supported()
        while step<args.updates and not halted:
            x,y,pixels=to_device(train.sample(step,args.batch,args.seed),device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16) if use_bf16 else nullcontext():
                nll,ink=model.loss(x,y,pixels)
                loss=nll+.12*ink
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            step+=1
            targets+=int((y>=0).sum())
            if step%args.save_every==0:
                save_training(output,model,optimizer,binding,step,targets)
                print(f"Update {step}, {targets} target tokens, batch loss {float(nll.detach()):.4f}",flush=True)
        save_training(output,model,optimizer,binding,step,targets)
        scores=export(output,model,parent,step,targets,val,device)
        print(f"Saved {output/'checkpoint'} at local update {step}, validation {scores}",flush=True)
    lock.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",required=True,type=Path)
    p.add_argument("--validation",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--initial",type=Path,default=ASSETS)
    p.add_argument("--updates",type=int,default=1000,help="Total local optimizer steps including resumed work")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--lr",type=float,default=0.0001)
    p.add_argument("--seed",type=int,default=612124)
    p.add_argument("--save-every",type=int,default=100)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
