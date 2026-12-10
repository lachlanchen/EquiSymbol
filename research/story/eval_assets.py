"""Fetch the original evaluation data and the SHA-bound public Qwen weights."""
from pathlib import Path
from research.chat_assets import BASE, CHECKPOINT, REVISION, WEIGHTS, fetch
from research.sweep import WIKI_PINS

WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def main():
    cache=Path.home()/".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"/REVISION
    for name in ("config.json","tokenizer.json","tokenizer_config.json","generation_config.json","model.safetensors"):
        p=CHECKPOINT/name
        if (cache/name).is_file() and not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            p.symlink_to((cache/name).resolve())
        fetch(BASE+"/resolve/"+REVISION+"/"+name+"?download=true",p,WEIGHTS if name=="model.safetensors" else None)
    for split,pin in WIKI_PINS.items():
        name=split+"-00000-of-00001.parquet"
        fetch("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"+WIKI_REV+"/wikitext-2-raw-v1/"+name,
              Path(".local/wiki")/name,pin)


if __name__=="__main__":
    main()
