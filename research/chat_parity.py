"""Check full distributions and free conversations after exact regrouping."""
import json
from pathlib import Path
import torch
from radial.chat import complete,hierarchical_log_probs
from radial.reading import Reader
from research.chat_assets import CHECKPOINT,WEIGHTS,checksum
from research.sweep import write


def main():
    if checksum(CHECKPOINT/"model.safetensors")!=WEIGHTS:raise ValueError("Unexpected base")
    torch.set_num_threads(2)
    reader=Reader(device="cuda")
    prompts=["用两句话解释月亮为什么有圆缺。","Write a Python function that returns the larger of two numbers.",
             "小青有12颗糖，给弟弟5颗，又买了3颗。她有几颗？","Explain why a wet towel dries faster in moving air.",
             "Translate into English: 她把蓝色的杯子放回了书架。","Alice left the room before Bob arrived. Were they necessarily there together? Explain briefly."]
    results=[]
    max_err=max_grad=0.
    tested=0
    for prompt in prompts:
        ids=reader.tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        with torch.no_grad():
            h=reader.net.model(torch.tensor([ids],device="cuda")).last_hidden_state[0]
            logits=reader.net.lm_head(h).double()
        for batch in logits.split(8):
            x=batch.detach().requires_grad_(True)
            a=x.log_softmax(-1)
            b=hierarchical_log_probs(x)
            y=torch.arange(len(x),device=x.device)
            target=x.detach().argmax(-1)
            ga,=torch.autograd.grad(-a[y,target].sum(),x)
            gb,=torch.autograd.grad(-b[y,target].sum(),x)
            max_err=max(max_err,(a-b).abs().max().item())
            max_grad=max(max_grad,(ga-gb).abs().max().item())
            tested+=len(x)
        full=complete(reader,prompt,"flat",80)
        routed=complete(reader,prompt,"hierarchical",80)
        results.append(dict(prompt=prompt,flat=full,radial=routed,identical=full==routed))
    out=dict(base=WEIGHTS,prompts=results,contexts=tested,vocabulary=reader.size,
             log_probability_max_error=max_err,gradient_max_error=max_grad)
    write(Path("evidence/reading/chat-parity.json"),out)
    print(tested,max_err,max_grad,[r["identical"] for r in results],flush=True)

if __name__=="__main__":main()
