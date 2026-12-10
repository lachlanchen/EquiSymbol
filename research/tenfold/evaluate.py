"""Evaluate the frozen tenfold study. Run only after development selection."""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from radial.story_runtime import load
from research.chat_assets import checksum
from research.extended.external_eval import by_task, fact
from research.story.data import BOUNDARY, key
from research.story.evaluate import PROMPTS, measure
from research.story.train import write
from research.sweep import wikipedia
from research.tenfold.data import OUT, WORK
from research.tenfold.train import JOBS, ROOT

SEED = 20261212
MINIMIND_CODE = "858008eb98da4428f78053a1cc4d3a3bd5973629"
MINIMIND_WEIGHT = "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"
MINIMIND_PATH = Path(os.environ.get("EQUISYMBOL_MINIMIND_WEIGHTS",
    "../ImagizedLanguageModel/artifacts/minimind_reference/full_sft_768.pth"))


class MiniMind(torch.nn.Module):
    def __init__(self, repo=Path("../minimind"), weights=MINIMIND_PATH):
        super().__init__()
        revision = subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
        module = "model/model_minimind.py"
        original = subprocess.check_output(["git","-C",str(repo),"show",revision+":"+module])
        if revision != MINIMIND_CODE or original != (repo/module).read_bytes() or checksum(weights) != MINIMIND_WEIGHT:
            raise ValueError("MiniMind source or checkpoint mismatch")
        sys.path.insert(0,str(repo.resolve()))
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
        self.net = MiniMindForCausalLM(MiniMindConfig())
        self.net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
        self.codec = AutoTokenizer.from_pretrained(repo/"model",local_files_only=True)
        self.eval()

    def encode(self,text):
        return self.codec.encode(text,add_special_tokens=False)

    def decode(self,ids):
        return self.codec.decode(ids,clean_up_tokenization_spaces=False)

    def next_logp(self,ids):
        return self.net(ids,use_cache=False,logits_to_keep=1).logits[:,-1].float().log_softmax(-1)

    def losses(self,x,y):
        logits = self.net(x,use_cache=False).logits
        return F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction="none").reshape_as(y)


def sample(model,encode,decode,bos,eos,prompt):
    rng = torch.Generator(device="cuda").manual_seed(23)
    history = [bos,*encode(prompt)]
    outputs = []
    stop = "limit"
    for _ in range(100):
        x = torch.tensor([history[-256:]],device="cuda")
        scores,tokens = model.next_logp(x)[0].topk(40)
        token = int(tokens[torch.multinomial((scores/.8).softmax(0),1,generator=rng)])
        if token in eos:
            stop = "eos"
            break
        history.append(token)
        outputs.append(token)
    return dict(prompt=prompt,text=decode(outputs),ids=outputs,stop=stop)


def paired(values,base,sizes):
    diff = np.array(values)-np.array(base)
    sizes = np.asarray(sizes)
    draws = np.random.default_rng(SEED).integers(len(diff),size=(10000,len(diff)))
    bootstrap = diff[draws].sum(1)/sizes[draws].sum(1)
    return dict(delta=float(diff.sum()/sizes.sum()),ci=np.quantile(bootstrap,[.025,.975]).tolist())


def metrics(arms,lengths,split):
    result = {}
    reference = arms["reference"]
    for arm,record in arms.items():
        stats = {}
        for label,slice_ in [("stories",slice(None,split)),("wiki",slice(split,None))]:
            denom = lengths[slice_]
            values = [v["bits"] for v in record["documents"][slice_]]
            base = [v["bits"] for v in reference["documents"][slice_]]
            stats[label] = dict(bits_per_byte=sum(values)/sum(denom),**paired(values,base,denom))
        stats["facts"] = by_task(record["facts"])
        def greedy(row):
            return [int(all(x["greedy_correct"] for x in q["rows"])) for q in row["facts"]]
        stats["free_pairs"] = paired(greedy(record),greedy(reference),[1]*len(record["facts"]))
        stats["story_gate"] = bool(stats["stories"]["ci"][1] <= .010)
        stats["historical_story_gate"] = bool(stats["stories"]["ci"][1] <= .050)
        stats["free_gate"] = bool(stats["free_pairs"]["ci"][0] >= -.05)
        stats["both_primary_gates"] = stats["story_gate"] and stats["free_gate"]
        result[arm] = stats
    return result


@torch.inference_mode()
def main():
    selection = json.loads((OUT/"selection.json").read_text())
    reservation = json.loads((OUT/"reservation.json").read_text())
    if checksum(WORK/"stories.json") != reservation["ordered_texts"]:
        raise ValueError("Test source mismatch")
    stories = json.loads((WORK/"stories.json").read_text())
    assert [key(t) for t in stories] == reservation["stories"]
    previous = set(json.loads(Path("evidence/extended/test.json").read_text())["ids"])
    wiki = []
    for _,_,article in wikipedia(Path(".local/wiki"))["test"]:
        raw = article.encode()
        prefix = raw[:512].decode(errors="ignore")
        if len(raw)>=512 and prefix not in wiki and hashlib.sha256(prefix.encode()).hexdigest() not in previous:
            wiki.append(prefix)
        if len(wiki)==64:
            break
    assert wiki
    texts = stories+wiki
    lengths = [len(t.encode()) for t in texts]
    paths = {k:WORK/k for k,_,_ in JOBS}
    clock = {}
    for name in ["scratch","scratch2","scratch3","flat"]:
        run = json.loads((OUT/(name+"-fit.json")).read_text())
        folder = WORK/(name+"-20min")
        manifest = json.loads((folder/"release.json").read_text())
        same = manifest["files"]["story.safetensors"] == selection["checkpoints"][name]
        if not same:
            paths[name+"-20min"] = folder
        clock[name] = dict(step=manifest["step"],row=name if same else name+"-20min",
                           seconds=next(r["seconds"] for r in run["curve"] if r["step"]==manifest["step"]))
    paths.update(reference=Path("docs/model"),largeflat=ROOT/"final-flat",capacity=ROOT/"final-capacity",minimind=None)
    arms = {}
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    for name,folder in paths.items():
        weight = MINIMIND_WEIGHT if folder is None else checksum(folder/"story.safetensors")
        if name in selection["checkpoints"]:
            assert selection["checkpoints"][name]==weight
        cache = WORK/(name+"-evaluation.json")
        binding = dict(weight=weight,selection=checksum(OUT/"selection.json"),reservation=checksum(OUT/"reservation.json"),
                       evaluator=checksum(Path(__file__)),wiki=[key(t) for t in wiki])
        if cache.exists():
            arm = json.loads(cache.read_text())
            if arm["binding"]==binding:
                arms[name]=arm
                continue
        if folder is None:
            model = MiniMind().cuda()
            encode,decode = model.encode,model.decode
            bos,eos = model.codec.bos_token_id,{model.codec.eos_token_id}
        else:
            model,codec = load(folder)
            model = model.cuda()
            encode,decode,bos,eos = codec.encode,codec.decode,BOUNDARY,{BOUNDARY}
        tic = time.monotonic()
        documents = measure(model,encode,decode,bos,texts)
        facts = [fact(model,encode,decode,bos,eos,item) for item in reservation["probes"]]
        samples = [sample(model,encode,decode,bos,eos,p) for p in PROMPTS]
        arms[name] = dict(binding=binding,parameters=sum(v.numel() for v in model.parameters()),
                          documents=documents,facts=facts,samples=samples,seconds=time.monotonic()-tic)
        write(cache,arms[name])
        print("evaluated",name,len(documents),len(facts),flush=True)
        del encode,decode,model
        torch.cuda.empty_cache()
    write(OUT/"measurements.json",dict(sha256=[hashlib.sha256(t.encode()).hexdigest() for t in texts],bytes=lengths,
                                        story_count=len(stories),arms=arms))
    result = dict(selected=selection["selected"],clock=clock,n_stories=len(stories),n_wiki=len(wiki),
                  reservation=checksum(OUT/"reservation.json"),selection=checksum(OUT/"selection.json"),
                  measurements=checksum(OUT/"measurements.json"),models=metrics(arms,lengths,len(stories)))
    write(OUT/"result.json",result)
    print("result",checksum(OUT/"result.json"),flush=True)


if __name__=="__main__":
    main()
